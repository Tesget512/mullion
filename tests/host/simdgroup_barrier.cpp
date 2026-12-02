// contract: an implicit threadgroup-memory barrier introduced for SIMD-group coherence is an execution barrier, so it
// may only be placed where every lane is proven to reach it. a store in a branch reached by one thread does not get
// one; a store on the entry path keeps the automatic SIMD barrier, and a shader's explicit workgroup barrier remains.
#include "transforms/simdgroup_implicit_membarrier.hpp"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include <cstdio>
#include <string>

using namespace llvm;

static Function *
make_kernel(Module &module, const char *name, bool divergent, bool explicit_workgroup_barrier) {
  auto &context = module.getContext();
  auto *i32 = Type::getInt32Ty(context);
  auto *kernel = Function::Create(
      FunctionType::get(Type::getVoidTy(context), {i32}, false), GlobalValue::ExternalLinkage, name, module
  );
  auto *entry = BasicBlock::Create(context, "entry", kernel);
  auto *shared = cast<GlobalVariable>(module.getNamedGlobal("shared"));
  auto *zero = ConstantInt::get(i32, 0);
  IRBuilder<> builder(entry);
  auto *index = builder.CreateAnd(kernel->getArg(0), ConstantInt::get(i32, 1));

  auto store_and_load = [&](BasicBlock *block) {
    builder.SetInsertPoint(block);
    auto *store_address = builder.CreateInBoundsGEP(shared->getValueType(), shared, {zero, zero});
    builder.CreateStore(kernel->getArg(0), store_address);
    if (explicit_workgroup_barrier) {
      auto barrier = module.getOrInsertFunction(
          "air.wg.barrier", FunctionType::get(Type::getVoidTy(context), {i32, i32}, false)
      );
      builder.CreateCall(barrier, {ConstantInt::get(i32, 2), ConstantInt::get(i32, 1)});
    }
    auto *load_address = builder.CreateInBoundsGEP(shared->getValueType(), shared, {zero, index});
    builder.CreateLoad(i32, load_address);
  };

  if (!divergent) {
    store_and_load(entry);
    builder.CreateRetVoid();
    return kernel;
  }

  auto *then = BasicBlock::Create(context, "thread_zero", kernel);
  auto *join = BasicBlock::Create(context, "join", kernel);
  builder.CreateCondBr(
      builder.CreateICmpEQ(kernel->getArg(0), zero), then, join
  );
  store_and_load(then);
  builder.SetInsertPoint(then);
  builder.CreateBr(join);
  builder.SetInsertPoint(join);
  builder.CreateRetVoid();
  return kernel;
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
  module.getOrInsertNamedMetadata("air.kernel");
  new GlobalVariable(
      module, ArrayType::get(Type::getInt32Ty(context), 2), false, GlobalValue::InternalLinkage,
      ConstantAggregateZero::get(ArrayType::get(Type::getInt32Ty(context), 2)), "shared", nullptr,
      GlobalVariable::NotThreadLocal, 3
  );

  auto *uniform = make_kernel(module, "uniform", false, false);
  auto *divergent = make_kernel(module, "divergent", true, false);
  auto *explicit_sync = make_kernel(module, "explicit_sync", false, true);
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
  for (auto *kernel : {uniform, divergent, explicit_sync})
    pass.run(*kernel, function_analyses);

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
  printf("%s: %u wrong results\n", wrong ? "failed" : "passed", wrong);
  return wrong ? 1 : 0;
}
