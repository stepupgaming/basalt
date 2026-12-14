// include/basalt/core/variant_hook.hpp - a weight variant the model can switch to between requests (a LoRA merged
// offline into side copies of some sections). The model sets the hook at load; the serve loop's PROBE variant N
// calls it once every slot is idle and every kept conversation is dropped (their K/V came from the other weights).
#pragma once

#include <string>

namespace basalt::core {

struct VariantHook {
    bool (*select)(int which, std::string& err) = nullptr;   ///< 0: the pack's own weights, 1: the variant
    int (*current)() = nullptr;
    std::string off;   ///< why no variant is set for this engine's model (shown when one is asked for), or empty
};

inline VariantHook& variant_hook() {
    static VariantHook h;
    return h;
}

}  // namespace basalt::core
