// contract: an implicit threadgroup-memory execution barrier may be inserted only in an AIR kernel at a block that
// postdominates entry and has no path back to itself. divergent branches, reducible or irreducible cycles, and helper
// functions do not receive one; a postdominating join keeps it, and explicit workgroup barriers remain untouched.
#include "transforms/simdgroup_implicit_membarrier.hpp"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include <cstdio>
#include <string>

using namespace llvm;

static Function *
make_function(Module &module, const char *name) {
  auto &context = module.getContext();
  return Function::Create(
      FunctionType::get(Type::getVoidTy(context), {Type::getInt32Ty(context)}, false),
      GlobalValue::ExternalLinkage, name, module
  );
}

static void
mark_kernel(Module &module, Function *function) {
  auto *entry = ConstantAsMetadata::get(function);
  auto *metadata = MDNode::get(module.getContext(), {entry});
  module.getOrInsertNamedMetadata("air.kernel")->addOperand(metadata);
}

static void
store_and_load(Module &module, Function *function, BasicBlock *block, bool explicit_workgroup_barrier) {
  auto &context = module.getContext();
  auto *i32 = Type::getInt32Ty(context);
  auto *shared = cast<GlobalVariable>(module.getNamedGlobal("shared"));
  IRBuilder<> builder(block);
  auto *zero = builder.getInt32(0);
  auto *index = builder.CreateAnd(function->getArg(0), builder.getInt32(1));
  auto *store_address = builder.CreateInBoundsGEP(shared->getValueType(), shared, {zero, zero});
  builder.CreateStore(function->getArg(0), store_address);
  if (explicit_workgroup_barrier) {
    auto barrier = module.getOrInsertFunction(
        "air.wg.barrier", FunctionType::get(Type::getVoidTy(context), {i32, i32}, false)
    );
    builder.CreateCall(barrier, {builder.getInt32(2), builder.getInt32(1)});
  }
  auto *load_address = builder.CreateInBoundsGEP(shared->getValueType(), shared, {zero, index});
  builder.CreateLoad(i32, load_address);
}

static Function *
make_branch_kernel(Module &module, const char *name, bool divergent, bool explicit_workgroup_barrier) {
  auto &context = module.getContext();
  auto *kernel = make_function(module, name);
  mark_kernel(module, kernel);
  auto *entry = BasicBlock::Create(context, "entry", kernel);
  IRBuilder<> builder(entry);
  if (!divergent) {
    store_and_load(module, kernel, entry, explicit_workgroup_barrier);
    builder.CreateRetVoid();
    return kernel;
  }

  auto *then = BasicBlock::Create(context, "thread_zero", kernel);
  auto *join = BasicBlock::Create(context, "join", kernel);
  builder.CreateCondBr(
      builder.CreateICmpEQ(kernel->getArg(0), builder.getInt32(0)), then, join
  );
  store_and_load(module, kernel, then, explicit_workgroup_barrier);
  builder.SetInsertPoint(then);
  builder.CreateBr(join);
  builder.SetInsertPoint(join);
  builder.CreateRetVoid();
  return kernel;
}

static Function *
make_postdominating_join(Module &module) {
  auto &context = module.getContext();
  auto *kernel = make_function(module, "postdominating_join");
  mark_kernel(module, kernel);
  auto *entry = BasicBlock::Create(context, "entry", kernel);
  auto *left = BasicBlock::Create(context, "left", kernel);
  auto *right = BasicBlock::Create(context, "right", kernel);
  auto *join = BasicBlock::Create(context, "join", kernel);
  IRBuilder<> builder(entry);
  builder.CreateCondBr(
      builder.CreateICmpEQ(kernel->getArg(0), builder.getInt32(0)), left, right
  );
  builder.SetInsertPoint(left);
  builder.CreateBr(join);
  builder.SetInsertPoint(right);
  builder.CreateBr(join);
  store_and_load(module, kernel, join, false);
  builder.SetInsertPoint(join);
  builder.CreateRetVoid();
  return kernel;
}

static Function *
make_natural_loop(Module &module) {
  auto &context = module.getContext();
  auto *kernel = make_function(module, "natural_loop");
  mark_kernel(module, kernel);
  auto *entry = BasicBlock::Create(context, "entry", kernel);
  auto *loop = BasicBlock::Create(context, "loop", kernel);
  auto *exit = BasicBlock::Create(context, "exit", kernel);
  IRBuilder<> builder(entry);
  builder.CreateBr(loop);
  store_and_load(module, kernel, loop, false);
  builder.SetInsertPoint(loop);
  builder.CreateCondBr(
      builder.CreateICmpULT(kernel->getArg(0), builder.getInt32(2)), loop, exit
  );
  builder.SetInsertPoint(exit);
  builder.CreateRetVoid();
  return kernel;
}

static Function *
make_irreducible_cycle(Module &module) {
  auto &context = module.getContext();
  auto *kernel = make_function(module, "irreducible_cycle");
  mark_kernel(module, kernel);
  auto *entry = BasicBlock::Create(context, "entry", kernel);
  auto *east = BasicBlock::Create(context, "east", kernel);
  auto *store = BasicBlock::Create(context, "store", kernel);
  auto *path = BasicBlock::Create(context, "path", kernel);
  IRBuilder<> builder(entry);
  builder.CreateCondBr(
      builder.CreateICmpEQ(kernel->getArg(0), builder.getInt32(0)), east, store
  );
  builder.SetInsertPoint(east);
  builder.CreateBr(store);
  store_and_load(module, kernel, store, false);
  builder.SetInsertPoint(store);
  builder.CreateCondBr(
      builder.CreateICmpEQ(kernel->getArg(0), builder.getInt32(1)), east, path
  );
  builder.SetInsertPoint(path);
  builder.CreateRetVoid();
  return kernel;
}

static Function *
make_divergent_helper(Module &module, Function *&caller) {
  auto &context = module.getContext();
  auto *helper = make_function(module, "helper");
  auto *helper_entry = BasicBlock::Create(context, "entry", helper);
  store_and_load(module, helper, helper_entry, false);
  IRBuilder<> helper_builder(helper_entry);
  helper_builder.CreateRetVoid();

  caller = make_function(module, "helper_caller");
  mark_kernel(module, caller);
  auto *entry = BasicBlock::Create(context, "entry", caller);
  auto *call = BasicBlock::Create(context, "call", caller);
  auto *join = BasicBlock::Create(context, "join", caller);
  IRBuilder<> builder(entry);
  builder.CreateCondBr(
      builder.CreateICmpEQ(caller->getArg(0), builder.getInt32(0)), call, join
  );
  builder.SetInsertPoint(call);
  builder.CreateCall(helper, {caller->getArg(0)});
  builder.CreateBr(join);
  builder.SetInsertPoint(join);
  builder.CreateRetVoid();
  return helper;
}

static unsigned
count_calls(const Function &function, StringRef name) {
  unsigned count = 0;
  for (auto &block : function)
    for (auto &instruction : block)
      if (auto *call = dyn_cast<CallInst>(&instruction))
        if (auto *callee = call->getCalledFunction(); callee && callee->getName() == name)
          count++;
  return count;
}

int
main() {
  LLVMContext context;
  Module module("simdgroup-barrier", context);
  auto *shared_type = ArrayType::get(Type::getInt32Ty(context), 2);
  new GlobalVariable(
      module, shared_type, false, GlobalValue::InternalLinkage,
      ConstantAggregateZero::get(shared_type), "shared", nullptr,
      GlobalVariable::NotThreadLocal, 3
  );

  auto *uniform = make_branch_kernel(module, "uniform", false, false);
  auto *divergent = make_branch_kernel(module, "divergent", true, false);
  auto *explicit_sync = make_branch_kernel(module, "explicit_sync", false, true);
  auto *postdominating_join = make_postdominating_join(module);
  auto *natural_loop = make_natural_loop(module);
  auto *irreducible_cycle = make_irreducible_cycle(module);
  Function *helper_caller = nullptr;
  auto *helper = make_divergent_helper(module, helper_caller);

  std::string errors;
  raw_string_ostream diagnostics(errors);
  if (verifyModule(module, &diagnostics)) {
    printf("wrong: test IR does not verify: %s\n", diagnostics.str().c_str());
    return 1;
  }

  PassBuilder builder;
  LoopAnalysisManager loop_analyses;
  FunctionAnalysisManager function_analyses;
  CGSCCAnalysisManager cgscc_analyses;
  ModuleAnalysisManager module_analyses;
  builder.registerModuleAnalyses(module_analyses);
  builder.registerCGSCCAnalyses(cgscc_analyses);
  builder.registerFunctionAnalyses(function_analyses);
  builder.registerLoopAnalyses(loop_analyses);
  builder.crossRegisterProxies(loop_analyses, function_analyses, cgscc_analyses, module_analyses);
  air::SimdgroupImplicitMemBarrierPass pass;
  for (auto *function :
       {uniform, divergent, explicit_sync, postdominating_join, natural_loop, irreducible_cycle, helper, helper_caller})
    pass.run(*function, function_analyses);

  std::string post_pass_errors;
  raw_string_ostream post_pass_diagnostics(post_pass_errors);
  if (verifyModule(module, &post_pass_diagnostics)) {
    printf("wrong: transformed IR does not verify: %s\n", post_pass_diagnostics.str().c_str());
    return 1;
  }

  unsigned wrong = 0;
  auto expect = [&](bool condition, const char *message) {
    if (!condition) {
      printf("wrong: %s\n", message);
      wrong++;
    }
  };
  expect(count_calls(*uniform, "air.simdgroup.barrier") == 1, "the uniform store lost its automatic SIMD barrier");
  expect(count_calls(*divergent, "air.simdgroup.barrier") == 0,
         "a thread-zero store received an execution barrier no other lane reaches");
  expect(count_calls(*divergent, "air.wg.barrier") == 0,
         "a divergent implicit barrier was rewritten as an explicit workgroup barrier");
  expect(count_calls(*explicit_sync, "air.wg.barrier") == 1, "the shader's explicit workgroup barrier was removed");
  expect(count_calls(*explicit_sync, "air.simdgroup.barrier") == 0,
         "an explicit workgroup barrier received a second implicit SIMD barrier");
  expect(count_calls(*postdominating_join, "air.simdgroup.barrier") == 1,
         "a postdominating acyclic join lost its automatic SIMD barrier");
  expect(count_calls(*natural_loop, "air.simdgroup.barrier") == 0,
         "a natural-loop store received an execution barrier");
  expect(count_calls(*irreducible_cycle, "air.simdgroup.barrier") == 0,
         "an irreducible-cycle store received an execution barrier");
  expect(count_calls(*helper, "air.simdgroup.barrier") == 0,
         "a helper reached only from a divergent branch received an execution barrier");
  printf("%s: %u wrong results\n", wrong ? "failed" : "passed", wrong);
  return wrong ? 1 : 0;
}
