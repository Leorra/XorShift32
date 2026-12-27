# XorShift32

Header-only, copyable C++23 implementation of Marsaglia’s XorShift32 pseudo-random number generator, modelling `std::uniform_random_bit_generator`.

**Not cryptographically secure.**

## Properties

- **Period and domain:** shifts `(13, 17, 5)`; period 2^32 - 1; outputs in `[1, 2^32 - 1]`. A zero seed is remapped to `default_seed` (`1337`).
- **Value semantics:** trivially copyable and usable in constant expressions. A copy continues from the same state as its source.
- **Thread safety:** none. Use one instance per thread or task, or lock around a shared one.
- **Reproducibility:** the same seed and call sequence give the same results. Record the seed if `time_seed` produced it. Standard distributions and `std::shuffle` may differ between library implementations.

## Interface

Everything is in namespace `xorshift32`. `default_seed`, `sanitise`, `step`, `make_seed` and `time_seed` are free; the other entries are members of `XorShift32`.

| Member | Description |
|---|---|
| `operator()`, `xorShift32()` | Next raw value |
| `setSeed(seed)` | Reset the state |
| `make_seed(value)` | Fold 64 bits into a non-zero 32-bit seed (MurmurHash3 finalizer) |
| `time_seed(stream = 0)` | Seed from Unix time in nanoseconds plus `stream` |
| `getRandomFloat()` | `float` in `[0, 1)` |
| `getRandomInt(n)` | Integer in `[0, n)`; fast, slightly biased |
| `getRandomIntUnbiased(n)` | Integer in `[0, n)`; unbiased over the full period, by rejection |

Both integer helpers return `0` when `n <= 1`.

## Usage

```cpp
#include "XorShift32.hpp"
#include <print>

int main() {
    xorshift32::XorShift32 rng { xorshift32::time_seed() };

    std::println("raw   = {}", rng());
    std::println("value = {}", rng.getRandomIntUnbiased(100));
    std::println("unit  = {}", rng.getRandomFloat());
}
```

Requires `<print>` for the example (GCC 14 or later with `-std=c++23`).

## Limitations

- Statistical quality is lower than that of PCG or xoshiro.
- Passing a generator by value duplicates its stream; pass by reference to advance the original.
- Equal seeds yield identical streams. Distinct seeds, including those from different `stream` numbers, do not guarantee distinct or non-overlapping streams.