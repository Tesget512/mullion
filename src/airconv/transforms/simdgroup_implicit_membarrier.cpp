#include "simdgroup_implicit_membarrier.hpp"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Analysis/CFG.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/MemorySSA.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/raw_ostream.h"
#include "../nt/air_builder.hpp"

namespace llvm::air {

static bool
isAIRKernel(Function &F) {
  auto *Kernels = F.getParent()->getNamedMetadata("air.kernel");
  if (!Kernels)
    return false;
  for (auto *Kernel : Kernels->operands()) {
    if (!Kernel->getNumOperands())
      continue;
    auto *Entry = dyn_cast<ConstantAsMetadata>(Kernel->getOperand(0));
    if (Entry && Entry->getValue() == &F)
      return true;
  }
  return false;
}

static bool
isInCycle(BasicBlock &BB) {
  for (auto *Successor : successors(&BB))
    if (isPotentiallyReachable(Successor, &BB))
      return true;
  return false;
}

static bool
isUniformlyExecuted(Instruction &Inst, FunctionAnalysisManager &AM) {
  auto &F = *Inst.getFunction();
  if (!isAIRKernel(F) || isInCycle(*Inst.getParent()))
    return false;
  auto &PostDominators = AM.getResult<PostDominatorTreeAnalysis>(F);
  return PostDominators.dominates(Inst.getParent(), &F.getEntryBlock());
}

PreservedAnalyses
SimdgroupImplicitMemBarrierPass::run(Function &F, FunctionAnalysisManager &AM) {
  if (!F.getParent()->getNamedMetadata("air.kernel"))
    return PreservedAnalyses::all();

  bool Changed = false;

  SmallVector<LoadInst *, 4> ToCheck;
  SmallDenseSet<Instruction *, 4> Fenced;

  auto &MemSSA = AM.getResult<MemorySSAAnalysis>(F).getMSSA();

  for (auto &BB : F) {
    for (auto &Inst : BB) {
      if (auto Load = llvm::dyn_cast<LoadInst>(&Inst)) {
        if (Load->getPointerAddressSpace() == 3)
          ToCheck.push_back(Load);
      }
    }
  }

  for (auto &Load : ToCheck) {
    auto MA = MemSSA.getMemoryAccess(Load);
    auto DefAccess = MA->getDefiningAccess();
    /**
    * We are only checking the simplest case: MemoryDef is a store to threadgroup memory
    * It's not complete, but good enough for all games I known requiring such warp-coherency behavior
    * A SIMD-group barrier is an execution barrier: inserting one under divergent control flow asks lanes that
    * cannot reach it to participate. This conservative intraprocedural gate accepts only an AIR kernel's acyclic
    * block that postdominates the entry.
    */
    if (auto Def = llvm::dyn_cast<MemoryDef>(DefAccess)) {
      auto DefInst = Def->getMemoryInst();
      if (Fenced.contains(DefInst))
        continue;
      if (auto Store = llvm::dyn_cast<StoreInst>(DefInst)) {
        if (Store->getPointerAddressSpace() == 3 && isUniformlyExecuted(*Store, AM)) {
          Fenced.insert(DefInst);
          IRBuilder<> builder(Store->getParent());
          if (Store->getNextNode())
            builder.SetInsertPoint(Store->getNextNode());
          AIRBuilder air(builder, nulls());
          // I expect atomic_thread_fence() to work, but no luck
          air.CreateBarrier(MemFlags::Threadgroup, true);
          Changed = true;
        }
      }
    }
  }

  return (Changed ? PreservedAnalyses::none() : PreservedAnalyses::all());
}
} // namespace llvm::air
