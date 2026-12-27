/*
====================================================================
[+] Copyable XorShift32 bit random number generator              [+]
[+] C++23 Code Standard                                          [+]
[+] https://github.com/Leorra/                                   [+]
====================================================================
*/

#pragma once

#include <chrono>
#include <cstdint>
#include <limits>
#include <random>
#include <type_traits>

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
		// A negative count converts modulo 2^64, which is well defined.
		return make_seed(static_cast<std::uint64_t>(ns) + stream);
	}

	/**
	 * @brief Copyable, non-synchronised Marsaglia XorShift32 pseudo-random generator.
	 *
	 * Properties:
	 *  - Shift triple (13, 17, 5): period 2^32 - 1 over the non-zero states.
	 *  - Output domain is [1, 2^32 - 1]; 0 is never produced.
	 *  - Models std::uniform_random_bit_generator.
	 *  - Equal states yield identical sequences; a copy continues from the same
	 *    state as its source.
	 *
	 * Limitations:
	 *  - NOT cryptographically secure.
	 *  - Low statistical quality compared to PCG or xoshiro.
	 *  - NOT thread-safe: use one instance per thread or task, or lock around a
	 *    shared one. Distinct seeds are positions on the same cycle, so
	 *    non-overlap is not guaranteed.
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

		constexpr void setSeed(const result_type seed) noexcept { state_ = sanitise(seed); }

		// Advances the state by one step and returns the new state.
		[[nodiscard]] constexpr result_type xorShift32() noexcept { return state_ = step(state_); }

		[[nodiscard]] constexpr result_type operator()() noexcept { return xorShift32(); }

		// Float in [0, 1) from the upper 24 bits. Zero has 255 preimages and every
		// other value 256, because state 0 is unreachable.
		[[nodiscard]] constexpr float getRandomFloat() noexcept {
			return static_cast<float>(xorShift32() >> 8U) * 0x1p-24F;
		}

		// Integer in [0, n) by multiply-shift without rejection: fast, with a
		// relative bias of order n / 2^32. Returns 0 for n <= 1.
		[[nodiscard]] constexpr result_type getRandomInt(const result_type n) noexcept {
			if (n <= 1U) { return 0U; }
			const auto product = std::uint64_t { xorShift32() - 1U } * n;
			return static_cast<result_type>(product >> 32U);
		}

		// Unbiased integer in [0, n) by multiply and reject over the R = 2^32 - 1
		// source values x in [0, R): result = x*n / R, low = x*n % R. Draws with
		// low < R % n are rejected. As R % n < n, that threshold is computed only
		// when low < n. No overflow: x*n <= (R - 1)*R < 2^64. Returns 0 for n <= 1.
		[[nodiscard]] constexpr result_type getRandomIntUnbiased(const result_type n) noexcept {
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
		result_type state_ { default_seed };
	};

	static_assert(std::uniform_random_bit_generator<XorShift32>);
	static_assert(std::is_trivially_copyable_v<XorShift32>);
	static_assert(step(1U) == 270'369U);
	static_assert(make_seed(0U) != 0U);

} // namespace xorshift32