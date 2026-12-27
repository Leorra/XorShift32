# XorShift32

Header-only, lock-free, thread-safe C++23 implementation of Marsaglia’s `XorShift32` pseudo-random number generator, modelling `std::uniform_random_bit_generator`.

Not cryptographically secure.

## Properties

- **Period and domain:** shifts `(13, 17, 5)`; period `2^32 - 1`; outputs in `[1, 2^32 - 1]`. A zero seed is remapped to `default_seed` (`1337`).
- **Concurrency:** an atomic `compare_exchange_weak` loop with `std::memory_order_relaxed`. No step is lost or duplicated, but the distribution of outputs among threads is non-deterministic.
- **Ownership:** neither copyable nor movable.

## Interface

| Member | Description |
| :--- | :--- |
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
    XorShift32 rng { XorShift32::time_seed() };

    std::println("raw   = {}", rng());
    std::println("value = {}", rng.getRandomIntUnbiased(100));
    std::println("unit  = {}", rng.getRandomFloat());
}