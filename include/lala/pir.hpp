// Copyright 2024 Pierre Talbot

#ifndef LALA_PC_PIR_HPP
#define LALA_PC_PIR_HPP

#include <optional>
#include "battery/vector.hpp"
#include "battery/unique_ptr.hpp"
#include "battery/shared_ptr.hpp"
#include "battery/root_ptr.hpp"
#include "battery/allocator.hpp"
#include "battery/algorithm.hpp"
#include "battery/bitset.hpp"

#include "lala/logic/logic.hpp"
#include "lala/logic/ternarize.hpp"
#include "lala/abstract_deps.hpp"
#include "lala/vstore.hpp"
#include "lala/zinterval.hpp"

namespace lala {

/** The language of PIR: the operators supported by the bytecodes `X = Y <op> Z`, from the smallest to the largest.
 * The propagators of the multiplication and integer divisions are large, thus an instantiation of PIR only contains the code of the operators of its language (this matters mostly for GPU kernels).
 *  - `NODIV_NOMOD_NOMUL`: addition, minimum, maximum, reified equality and inequality.
 *  - `NODIV_NOMOD`: `NODIV_NOMOD_NOMUL` and the multiplication.
 *  - `CP`: `NODIV_NOMOD` and the floor division `X = Y fdiv Z` where the lower bound of `Z` is non-negative (`Z = 0` is removed by propagation). The simplifier rewrites the truncated and Euclidean divisions of non-negative numbers, as usual in constraint programming, into a floor division.
 *  - `FULL`: all operators, without condition on the domains. */
enum class PIRLang : int { NODIV_NOMOD_NOMUL, NODIV_NOMOD, CP, FULL };

CUDA inline constexpr const char* name_of_pir_lang(PIRLang lang) {
  switch(lang) {
    case PIRLang::NODIV_NOMOD_NOMUL: return "nodiv_nomod_nomul";
    case PIRLang::NODIV_NOMOD: return "nodiv_nomod";
    case PIRLang::CP: return "cp";
    case PIRLang::FULL: return "full";
  }
  return "unknown";
}

template <class A, class Alloc, PIRLang PL> class PIR;
namespace impl {
  template <class>
  struct is_pir_like {
    static constexpr bool value = false;
  };
  template<class A, class Alloc, PIRLang PL>
  struct is_pir_like<PIR<A, Alloc, PL>> {
    static constexpr bool value = true;
  };
}

/** The operators of the bytecodes `X = Y <op> Z`. */
enum class PIROp : int { ZADD, ZMUL, ZMIN, ZMAX, ZTDIV, ZFDIV, ZCDIV, ZEDIV, ZEQ, ZLEQ };

/** The operator of the symbol `op`, or nothing if PIR does not support it. */
inline std::optional<PIROp> pir_op_of(SymID op) {
  switch(op) {
    case sig::ZADD: return PIROp::ZADD;
    case sig::ZMUL: return PIROp::ZMUL;
    case sig::ZMIN: return PIROp::ZMIN;
    case sig::ZMAX: return PIROp::ZMAX;
    case sig::ZTDIV: return PIROp::ZTDIV;
    case sig::ZFDIV: return PIROp::ZFDIV;
    case sig::ZCDIV: return PIROp::ZCDIV;
    case sig::ZEDIV: return PIROp::ZEDIV;
    case sig::ZEQ: return PIROp::ZEQ;
    case sig::ZLEQ: return PIROp::ZLEQ;
    default: return {};
  }
}

/** The symbol of the operator `op`. */
inline SymID symbol_of(PIROp op) {
  switch(op) {
    case PIROp::ZADD: return sig::ZADD;
    case PIROp::ZMUL: return sig::ZMUL;
    case PIROp::ZMIN: return sig::ZMIN;
    case PIROp::ZMAX: return sig::ZMAX;
    case PIROp::ZTDIV: return sig::ZTDIV;
    case PIROp::ZFDIV: return sig::ZFDIV;
    case PIROp::ZCDIV: return sig::ZCDIV;
    case PIROp::ZEDIV: return sig::ZEDIV;
    case PIROp::ZEQ: return sig::ZEQ;
    case PIROp::ZLEQ: return sig::ZLEQ;
  }
  assert(false);
  return sig::ZEQ;
}

/** This represents the constraints `X = Y [op] Z`, where `x`, `y` and `z` are the indices of the variables `X`, `Y` and `Z` in the sub-domain. */
struct bytecode_type {
  PIROp op;
  int x;
  int y;
  int z;
  constexpr bytecode_type() = default;
  constexpr bytecode_type(const bytecode_type&) = default;
  CUDA INLINE int operator[](int i) const {
    return i == 0 ? x : (i == 1 ? y : z);
  }
};

static_assert(sizeof(bytecode_type) == 4 * sizeof(int), "`PIR::load_deduce` loads a bytecode as an `int4`.");

/** PIR is an abstract transformer built on top of an abstract domain `A`.
    It is expected that `A` has a projection function `u = project(x)`.
    We also expect a `tell(x, u, has_changed)` function to join the abstract universe `u` in the domain of the variable `x`.
    An example of abstract domain satisfying these requirements is `VStore<Interval<ZInc>>`.

    The operators supported are given by the language `PL` (see `PIRLang`).
    A PIR can be copied into a PIR with a smaller language `PL2` if `smallest_language() <= PL2`: this must be checked by the caller, because the propagators outside of `PL2` would be ignored. */
template <class A, class Allocator = typename A::allocator_type, PIRLang PL = PIRLang::FULL>
class PIR {
public:
  using sub_type = A;
  using universe_type = typename A::universe_type;
  using basic_universe_type = typename universe_type::basic_type;
  using allocator_type = Allocator;
  using sub_allocator_type = typename A::allocator_type;
  using this_type = PIR<sub_type, allocator_type, PL>;

  constexpr static const PIRLang language = PL;

  template <class Alloc>
  struct snapshot_type
  {
    using sub_snap_type = A::template snapshot_type<Alloc>;
    int num_bytecodes;
    sub_snap_type sub_snap;

    CUDA snapshot_type(int num_bytecodes, sub_snap_type&& sub_snap)
      : num_bytecodes(num_bytecodes)
      , sub_snap(std::move(sub_snap))
    {}

    snapshot_type(const snapshot_type<Alloc>&) = default;
    snapshot_type(snapshot_type<Alloc>&&) = default;
    snapshot_type<Alloc>& operator=(snapshot_type<Alloc>&&) = default;
    snapshot_type<Alloc>& operator=(const snapshot_type<Alloc>&) = default;

    template <class SnapshotType>
    CUDA snapshot_type(const SnapshotType& other, const Alloc& alloc = Alloc{})
      : num_bytecodes(other.num_bytecodes)
      , sub_snap(other.sub_snap, alloc)
    {}
  };

  using sub_ptr = abstract_ptr<sub_type>;

  constexpr static const char* name = "PIR";

  template <class A2, class Alloc2, PIRLang PL2>
  friend class PIR;

  using bytecodes_type = battery::vector<bytecode_type, allocator_type>;
private:
  sub_ptr sub;

  const basic_universe_type ZERO;
  const basic_universe_type ONE;

  static_assert(sizeof(int) == sizeof(PIROp), "The size of PIROp must be equal to the size of an int.");

  using bytecodes_ptr = battery::root_ptr<battery::vector<bytecode_type, allocator_type>, allocator_type>;

  /** We represent the constraints X = Y [op] Z. */
  bytecodes_ptr bytecodes;

  /** When false, skip the operator-based sort in deduce(tell_type).
   *  Set to false when loading a pre-ordered TCN to preserve file order. */
  bool sort_bytecodes;

public:
  template <class Alloc, class SubType>
  struct interpreted_type {
    SubType sub_value;
    battery::vector<bytecode_type, Alloc> bytecodes;

    interpreted_type(interpreted_type&&) = default;
    interpreted_type& operator=(interpreted_type&&) = default;
    interpreted_type(const interpreted_type&) = default;

    CUDA interpreted_type(const SubType& sub_value, const Alloc& alloc = Alloc{})
      : sub_value(sub_value)
      , bytecodes(alloc)
    {}

    CUDA interpreted_type(const Alloc& alloc = Alloc{})
      : interpreted_type(SubType(alloc), alloc)
    {}

    template <class InterpretedType>
    CUDA interpreted_type(const InterpretedType& other, const Alloc& alloc = Alloc{})
      : sub_value(other.sub_value, alloc)
      , bytecodes(other.bytecodes, alloc)
    {}

    template <class Alloc2, class SubType2>
    friend struct interpreted_type;
  };

  template <class Alloc>
  using tell_type = interpreted_type<Alloc, typename sub_type::template tell_type<Alloc>>;

  template <class Alloc>
  using ask_type = interpreted_type<Alloc, typename sub_type::template ask_type<Alloc>>;

  CUDA PIR(sub_ptr sub, const allocator_type& alloc = allocator_type{})
   : sub(std::move(sub))
   , ZERO(basic_universe_type(0, 0))
   , ONE(basic_universe_type(1, 1))
   , bytecodes(battery::allocate_root<bytecodes_type, allocator_type>(alloc, alloc))
   , sort_bytecodes(true)
  {}

  template <class PIR2>
  CUDA PIR(const PIR2& other, sub_ptr sub, const allocator_type& alloc = allocator_type{})
   : sub(sub)
   , ZERO(basic_universe_type(0, 0))
   , ONE(basic_universe_type(1, 1))
   , bytecodes(battery::allocate_root<bytecodes_type, allocator_type>(alloc, *(other.bytecodes), alloc))
   , sort_bytecodes(other.sort_bytecodes)
  {
    assert(all_supported());
  }

  CUDA PIR(PIR&& other)
    : sub(std::move(other.sub))
    , ZERO(std::move(other.ZERO))
    , ONE(std::move(other.ONE))
    , bytecodes(std::move(other.bytecodes))
    , sort_bytecodes(other.sort_bytecodes)
  {}

  /** `true` if the operator `op` belongs to the language of this PIR. */
  CUDA static constexpr bool supports(PIROp op) {
    switch(op) {
      case PIROp::ZMUL: return PL >= PIRLang::NODIV_NOMOD;
      case PIROp::ZFDIV: return PL >= PIRLang::CP;
      case PIROp::ZTDIV:
      case PIROp::ZCDIV:
      case PIROp::ZEDIV: return PL == PIRLang::FULL;
      default: return true;
    }
  }

  /** The smallest language supporting all the bytecodes, given the current domains of the variables.
   * It stays valid when the domains are narrowed. */
  CUDA PIRLang smallest_language() const {
    PIRLang lang = PIRLang::NODIV_NOMOD_NOMUL;
    for(int i = 0; i < bytecodes->size(); ++i) {
      const bytecode_type& bytecode = (*bytecodes)[i];
      switch(bytecode.op) {
        case PIROp::ZMUL: {
          if(lang < PIRLang::NODIV_NOMOD) { lang = PIRLang::NODIV_NOMOD; }
          break;
        }
        case PIROp::ZFDIV: {
          basic_universe_type z((*sub)[bytecode.z]);
          if(!(z.lb() >= typename basic_universe_type::value_type{0})) { return PIRLang::FULL; }
          lang = PIRLang::CP;
          break;
        }
        case PIROp::ZTDIV:
        case PIROp::ZCDIV:
        case PIROp::ZEDIV: return PIRLang::FULL;
        default: break;
      }
    }
    return lang;
  }

private:
  CUDA bool all_supported() const {
    return smallest_language() <= PL;
  }

  // When activated (`deps.is_shared_copy()`), we avoid copying the propagators and share them with the ones of the root `other`.
  // This allows to save up memory and to avoid contention on L2 cache among blocks.
  template<class A2, class Alloc2, PIRLang PL2, class... Allocators>
  CUDA static bytecodes_ptr init_bytecodes(const PIR<A2, Alloc2, PL2>& other, AbstractDeps<Allocators...>& deps) {
    auto alloc = deps.template get_allocator<allocator_type>();
    if constexpr(std::is_same_v<allocator_type, Alloc2>) {
      if(deps.is_shared_copy()) {
        assert(static_cast<bool>(other.bytecodes));
        return other.bytecodes;
      }
    }
    bytecodes_ptr r = battery::allocate_root<bytecodes_type, allocator_type>(alloc, *(other.bytecodes), alloc);
    return std::move(r);
  }

public:
  template<class A2, class Alloc2, PIRLang PL2, class... Allocators>
  CUDA PIR(const PIR<A2, Alloc2, PL2>& other, AbstractDeps<Allocators...>& deps)
   : sub(deps.template clone<A>(other.sub))
   , ZERO(other.ZERO)
   , ONE(other.ONE)
   , bytecodes(init_bytecodes(other, deps))
   , sort_bytecodes(other.sort_bytecodes)
  {
    assert(all_supported());
  }

  /** Disable the operator-based sort applied after each tell.
   *  Call this before interpreting a pre-ordered TCN to preserve file order. */
  void disable_sort_bytecodes() {
    sort_bytecodes = false;
  }

  CUDA allocator_type get_allocator() const {
    return bytecodes.get_allocator();
  }

  /** The underlying store of variables. */
  CUDA sub_ptr subdomain() const {
    return sub;
  }

  /** A special symbolic element representing bottom. */
  CUDA static this_type bot(const allocator_type& alloc = allocator_type(),
    const sub_allocator_type& sub_alloc = sub_allocator_type())
  {
    return PIR{battery::allocate_shared<sub_type>(sub_alloc, sub_type::bot(sub_alloc)), alloc};
  }

  CUDA static this_type top(const allocator_type& alloc = allocator_type(),
    const sub_allocator_type& sub_alloc = sub_allocator_type())
  {
    return PIR{battery::allocate_shared<sub_type>(sub_alloc, sub_type::top(sub_alloc)), alloc};
  }

  /** Similar limitations than `PC::deduce`. */
  template <class Alloc2>
  CUDA bool deduce(const tell_type<Alloc2>& t) {
    bool has_changed = sub->deduce(t.sub_value);
    if(t.bytecodes.size() > 0) {
      bytecodes->reserve(bytecodes->size() + t.bytecodes.size());
      for(int i = 0; i < t.bytecodes.size(); ++i) {
        assert(supports(t.bytecodes[i].op));
        bytecodes->push_back(t.bytecodes[i]);
        if(t.bytecodes[i].op == PIROp::ZEQ || t.bytecodes[i].op == PIROp::ZLEQ) {
          sub->embed(t.bytecodes[i].x, basic_universe_type(0,1));
        }
      }
    /** This is sorting the constraints `X = Y <op> Z` according to <OP>.
     * Note that battery::sorti is much slower than std::sort, therefore the #ifdef.
     * Skipped when sort_bytecodes is false (e.g. when loading a pre-ordered TCN). */
    if(sort_bytecodes) {
    #ifdef __CUDA_ARCH__
      battery::sorti(*bytecodes,
        [&](int i, int j) { return (*bytecodes)[i].op < (*bytecodes)[j].op; });
    #else
      std::stable_sort(bytecodes->data(), bytecodes->data() + bytecodes->size(),
        [](const bytecode_type& a, const bytecode_type& b) {
          // return a.op < b.op;
          return a.op == b.op ? (a.y == b.y ? (a.x == b.x ? a.z < b.z : a.x < b.x) : a.y < b.y) : a.op < b.op;
        });
    #endif
    }
      has_changed = true;
    }
    return has_changed;
  }

  CUDA bool embed(int x, const universe_type& dom) {
    return sub->embed(x, dom);
  }

  CUDA INLINE bytecode_type load_deduce(int i) const {
  #ifdef __CUDA_ARCH__
    // Vectorize load (int4).
    int4 b4 = reinterpret_cast<int4*>(bytecodes->data())[i];
    return *reinterpret_cast<bytecode_type*>(&b4);
  #else
    return (*bytecodes)[i];
  #endif
  }

  CUDA bool ask(int i) const {
    return ask(load_deduce(i));
  }

  template <class Alloc2>
  CUDA bool ask(const ask_type<Alloc2>& t) const {
    for(int i = 0; i < t.bytecodes.size(); ++i) {
      if(!ask(t.bytecodes[i])) {
        return false;
      }
    }
    return sub->ask(t.sub_value);
  }

  CUDA int num_deductions() const {
    return bytecodes->size();
  }

  CUDA bool deduce(int i) {
    assert(i < num_deductions());
    return deduce(load_deduce(i));
  }

  using Itv = basic_universe_type;

private:
  /** Deduce the constraint `x = y <op> z` by running lala-interval's propagator for `<op>`.
   * The propagators are bidirectional: they narrow all three intervals. */
  CUDA INLINE static void propagate(PIROp op, Itv& r1, Itv& r2, Itv& r3) {
    assert(supports(op));
    switch(op) {
      case PIROp::ZEQ:  tell::zreq(r1, r2, r3); break;
      case PIROp::ZLEQ: tell::zrleq(r1, r2, r3); break;
      case PIROp::ZADD: tell::zadd(r1, r2, r3); break;
      case PIROp::ZMUL: if constexpr(PL >= PIRLang::NODIV_NOMOD) { tell::zmul(r1, r2, r3); } break;
      case PIROp::ZMIN: tell::zmin(r1, r2, r3); break;
      case PIROp::ZMAX: tell::zmax(r1, r2, r3); break;
      case PIROp::ZFDIV: {
        if constexpr(PL == PIRLang::FULL) { tell::zfdiv(r1, r2, r3); }
        else if constexpr(PL == PIRLang::CP) {
          // `zfdiv_zpos` expects non-empty intervals, and removes the non-positive values of `r3`.
          if(!r1.is_bot() && !r2.is_bot() && !r3.is_bot()) { tell::zfdiv_zpos(r1, r2, r3); }
        }
        break;
      }
      case PIROp::ZTDIV: if constexpr(PL == PIRLang::FULL) { tell::ztdiv(r1, r2, r3); } break;
      case PIROp::ZCDIV: if constexpr(PL == PIRLang::FULL) { tell::zcdiv(r1, r2, r3); } break;
      case PIROp::ZEDIV: if constexpr(PL == PIRLang::FULL) { tell::zediv(r1, r2, r3); } break;
      default: assert(false);
    }
  }

public:
  CUDA bool ask(bytecode_type bytecode) const {
    Itv r1((*sub)[bytecode.x]);
    Itv r2((*sub)[bytecode.y]);
    Itv r3((*sub)[bytecode.z]);
    assert(supports(bytecode.op));
    switch(bytecode.op) {
      case PIROp::ZEQ:  return ask::zreq(r1, r2, r3);
      case PIROp::ZLEQ: return ask::zrleq(r1, r2, r3);
      case PIROp::ZADD: return ask::zadd(r1, r2, r3);
      case PIROp::ZMUL: if constexpr(PL >= PIRLang::NODIV_NOMOD) { return ask::zmul(r1, r2, r3); } else { return false; }
      case PIROp::ZMIN: return ask::zmin(r1, r2, r3);
      case PIROp::ZMAX: return ask::zmax(r1, r2, r3);
      case PIROp::ZTDIV: if constexpr(PL == PIRLang::FULL) { return ask::ztdiv(r1, r2, r3); } else { return false; }
      case PIROp::ZCDIV: if constexpr(PL == PIRLang::FULL) { return ask::zcdiv(r1, r2, r3); } else { return false; }
      case PIROp::ZFDIV: if constexpr(PL >= PIRLang::CP) { return ask::zfdiv(r1, r2, r3); } else { return false; }
      case PIROp::ZEDIV: if constexpr(PL == PIRLang::FULL) { return ask::zediv(r1, r2, r3); } else { return false; }
      default: assert(false); return false;
    }
  }

  CUDA bool deduce(bytecode_type bytecode) {
    Itv r1((*sub)[bytecode.x]);
    Itv r2((*sub)[bytecode.y]);
    Itv r3((*sub)[bytecode.z]);
    propagate(bytecode.op, r1, r2, r3);
    bool has_changed = sub->embed(bytecode.x, r1);
    has_changed |= sub->embed(bytecode.y, r2);
    has_changed |= sub->embed(bytecode.z, r3);
    return has_changed;
  }

  // Functions forwarded to the sub-domain `A`.

  /** `true` if the underlying abstract element is bot, `false` otherwise. */
  CUDA bool is_bot() const {
    return sub->is_bot();
  }

  /** `true` if the underlying abstract element is top and there is no deduction function, `false` otherwise. */
  CUDA bool is_top() const {
    return sub->is_top() && bytecodes->size() == 0;
  }

  CUDA auto /* universe_type or const universe_type& */ operator[](int x) const {
    return (*sub)[x];
  }

  CUDA auto /* universe_type or const universe_type& */ project(int x) const {
    return sub->project(x);
  }

  template <class Univ>
  CUDA void project(int x, Univ& u) const {
    sub->project(x, u);
  }

  CUDA int vars() const {
    return sub->vars();
  }

  template <class Alloc2 = allocator_type>
  CUDA snapshot_type<Alloc2> snapshot(const Alloc2& alloc = Alloc2()) const {
    assert(static_cast<bool>(bytecodes));
    return snapshot_type<Alloc2>(bytecodes->size(), sub->snapshot(alloc));
  }

  template <class Alloc2>
  CUDA void restore(const snapshot_type<Alloc2>& snap) {
    int n = bytecodes->size();
    for(int i = snap.num_bytecodes; i < n; ++i) {
      bytecodes->pop_back();
    }
    sub->restore(snap.sub_snap);
  }

  /** An abstract element is extractable when it is not equal to bot, if all propagators are entailed and if the underlying abstract element is extractable. */
  template <class ExtractionStrategy = NonAtomicExtraction>
  CUDA bool is_extractable(const ExtractionStrategy& strategy = ExtractionStrategy()) const {
    if(is_bot()) {
      return false;
    }
    for(int i = 0; i < bytecodes->size(); ++i) {
      if(!ask(i)) {
        return false;
      }
    }
    return sub->is_extractable(strategy);
  }

  /** Extract the current element into `ua`.
   * \pre `is_extractable()` must be `true`.
   * For efficiency reason, if `B` is a propagator completion, the propagators are not copied in `ua`.
   *   (It is OK, since they are entailed, they don't bring information anymore.) */
  template <class B>
  CUDA void extract(B& ua) const {
    if constexpr(impl::is_pir_like<B>::value) {
      sub->extract(*ua.sub);
    }
    else {
      sub->extract(ua);
    }
  }
};

}

#endif
