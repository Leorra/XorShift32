/*
====================================================================
[+] Lock-free thread-safe XorShift32 bit random number generator [+]
[+] C++23 Code Standard                                          [+]
[+] https://github.com/Leorra/                                   [+]
====================================================================
*/

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <random>

namespace xorshift32 {

	inline constexpr std::uint32_t default_seed { 1337U };
	static_assert(default_seed != 0U);

	// Zero is the absorbing state of XorShift and is remapped.
	[[nodiscard]] constexpr std::uint32_t sanitise(const std::uint32_t seed) noexcept {
		return seed == 0U ? default_seed : seed;
	}

	// One XorShift32 transition: a pure function, usable at compile time.
	[[nodiscard]] constexpr std::uint32_t step(std::uint32_t x) noexcept {
		x ^= x << 13U; x ^= x >> 17U; x ^= x << 5U; return x;
	}

	// Folds 64 bits into 32 and applies the MurmurHash3 finalizer, so that
	// nearby inputs yield well separated seeds.
	[[nodiscard]] constexpr std::uint32_t make_seed(const std::uint64_t value) noexcept {
		auto x = static_cast<std::uint32_t>(value ^ (value >> 32U));
		x ^= x >> 16U;
		x *= 0x85EB'CA6BU;
		x ^= x >> 13U;
		x *= 0xC2B2'AE35U;
		x ^= x >> 16U;
		return sanitise(x);
	}

	// Non-cryptographic seed from Unix time in nanoseconds. Pass a distinct
	// stream number (e.g. a thread index) for each instance.
	[[nodiscard]] inline std::uint32_t time_seed(const std::uint64_t stream = 0U) noexcept {
		const auto since_epoch = std::chrono::system_clock::now().time_since_epoch();
		const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(since_epoch).count();
		return make_seed(static_cast<std::uint64_t>(ns) + stream);
	}

	/**
	 * @brief Lock-free, thread-safe Marsaglia XorShift32 pseudo-random generator.
	 *
	 * Properties:
	 *  - Shift triple (13, 17, 5): period 2^32 - 1 over the non-zero states.
	 *  - Output domain is [1, 2^32 - 1]; 0 is never produced.
	 *  - Models std::uniform_random_bit_generator.
	 *  - Each successful CAS advances the shared state by exactly one step, so no
	 *    step is lost or duplicated. The distribution of outputs among threads is
	 *    non-deterministic.
	 *
	 * Limitations:
	 *  - NOT cryptographically secure.
	 *  - Low statistical quality compared to PCG or xoshiro.
	 *  - Contending threads serialise on one atomic. For hot loops use one
	 *    instance per thread, each with a DISTINCT seed: equal seeds yield
	 *    identical streams. Distinct seeds are different positions on the same
	 *    cycle, so non-overlap is not guaranteed.
	 *  - Non-copyable and non-movable.
	 */
	class XorShift32 {
	public:
		using result_type = std::uint32_t;

		[[nodiscard]] static constexpr result_type min() noexcept { return 1U; }

		[[nodiscard]] static constexpr result_type max() noexcept {
			return std::numeric_limits<result_type>::max();
		}

		constexpr XorShift32() noexcept = default;

		// The seed is used as given (0 is remapped). Small seeds yield weakly
		// diffused initial outputs; pass them through make_seed if that matters.
		constexpr explicit XorShift32(const result_type seed) noexcept : state_ { sanitise(seed) } {}

		XorShift32(const XorShift32&) = delete;
		XorShift32& operator=(const XorShift32&) = delete;

		void setSeed(const result_type seed) noexcept {
			state_.store(sanitise(seed), std::memory_order_relaxed);
		}

		// Advances the shared state by one step and returns the new state.
		// Relaxed ordering suffices: no other memory is published through it.
		[[nodiscard]] result_type xorShift32() noexcept {
			auto current = state_.load(std::memory_order_relaxed);
			result_type next {};
			do {
				next = step(current);
			} while (!state_.compare_exchange_weak(current, next, std::memory_order_relaxed));
			return next;
		}

		[[nodiscard]] result_type operator()() noexcept { return xorShift32(); }

		// Float in [0, 1) from the upper 24 bits. Zero has 255 preimages and every
		// other value 256, because state 0 is unreachable.
		[[nodiscard]] float getRandomFloat() noexcept {
			return static_cast<float>(xorShift32() >> 8U) * 0x1p-24F;
		}

		// Integer in [0, n) by multiply-shift without rejection: fast, with a
		// relative bias of order n / 2^32. Returns 0 for n <= 1.
		[[nodiscard]] result_type getRandomInt(const result_type n) noexcept {
			if (n <= 1U) { return 0U; }
			const auto product = std::uint64_t { xorShift32() - 1U } * n;
			return static_cast<result_type>(product >> 32U);
		}

		// Unbiased integer in [0, n): Lemire's method over the R = 2^32 - 1 source
		// values x in [0, R), with result = x*n / R and low = x*n % R. The surplus
		// draws are exactly those with low < R % n and are rejected. As R % n < n,
		// the threshold R % n (a hardware division) is computed only when low < n.
		// That path has probability about n / R, so it is rare only for small n.
		// Returns 0 for n <= 1.
		[[nodiscard]] result_type getRandomIntUnbiased(const result_type n) noexcept {
			if (n <= 1U) { return 0U; }
			constexpr std::uint64_t range { max() };

			const auto draw = [this, n] noexcept {
				return std::uint64_t { xorShift32() - 1U } * n;
			};

			auto product = draw();
			if (product % range < n) {
				const auto threshold = range % n;
				while (product % range < threshold) {
					product = draw();
				}
			}
			return static_cast<result_type>(product / range);
		}

	private:
		std::atomic<result_type> state_ { default_seed };

		static_assert(std::atomic<result_type>::is_always_lock_free);
	};

	static_assert(std::uniform_random_bit_generator<XorShift32>);
	static_assert(step(1U) == 270'369U);
	static_assert(make_seed(0U) != 0U);

} // namespace xorshift32