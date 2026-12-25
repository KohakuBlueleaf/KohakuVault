//! Plain numbers as eight bytes, which do not say whether the number is whole.
//!
//! Which of the two it is follows from its size, and that goes wrong for some. Those are
//! not written in this form; files of releases before 1.4.1 have them.

/// The bits of the "not a number" that processors make themselves.
const NAN_OF_PROCESSORS: i64 = 0xfff8_0000_0000_0000_u64 as i64;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Number {
    Whole(i64),
    Real(f64),
}

impl Number {
    fn bits(self) -> i64 {
        match self {
            Self::Whole(whole) => whole,
            Self::Real(real) => real.to_bits() as i64,
        }
    }

    fn is(self, other: Self) -> bool {
        matches!(self, Self::Whole(_)) == matches!(other, Self::Whole(_))
            && self.bits() == other.bits()
    }

    /// Whether this is a whole number that every release reads as one.
    pub(crate) fn is_small(self) -> bool {
        matches!(self, Self::Whole(whole) if whole.wrapping_abs() < 1_000_000_000_000)
    }

    /// The number of `bytes` as releases before 1.4.1 read it.
    fn read_before(bytes: [u8; 8]) -> Self {
        let (whole, real) = (i64::from_le_bytes(bytes), f64::from_le_bytes(bytes));
        let has_fraction = real.is_finite() && real.fract().abs() > 1e-9;
        if !has_fraction && Self::Whole(whole).is_small() {
            Self::Whole(whole)
        } else {
            Self::Real(real)
        }
    }

    /// The number of `bytes`.
    pub(crate) fn read(bytes: [u8; 8]) -> Self {
        let number = Self::read_before(bytes);
        let Self::Real(real) = number else {
            return number;
        };
        // Whole numbers of less than 53 bits look like a real one that nobody has.
        let whole = i64::from_le_bytes(bytes);
        let is_whole = match whole > 0 {
            true => real.is_subnormal(),
            false => real.is_nan() && whole != NAN_OF_PROCESSORS,
        };
        if is_whole {
            Self::Whole(whole)
        } else {
            number
        }
    }

    /// The eight bytes, if every release reads this very number from them.
    pub(crate) fn bytes(self) -> Option<[u8; 8]> {
        let bytes = self.bits().to_le_bytes();
        (self.is(Self::read_before(bytes)) && self.is(Self::read(bytes))).then_some(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_is_read_as_the_same_number() {
        let wholes = [0, 1, -1, 999_999_999_999, -999_999_999_999];
        let reals = [
            1.0,
            -1.5,
            1e-10,
            1e-200,
            1e300,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
            -f64::NAN,
        ];
        for number in wholes
            .map(Number::Whole)
            .into_iter()
            .chain(reals.map(Number::Real))
        {
            assert_eq!(number.bytes(), Some(number.bits().to_le_bytes()), "{number:?}");
        }
        let others = [
            Number::Whole(1_000_000_000_000),
            Number::Whole(-(1 << 40)),
            Number::Whole(i64::MAX),
            Number::Real(0.0),
            Number::Real(-0.0),
            Number::Real(5e-324),
            Number::Real(1e-310),
        ];
        for number in others {
            assert_eq!(number.bytes(), None, "{number:?}");
        }
    }

    #[test]
    fn whole_numbers_of_earlier_releases_are_whole() {
        for whole in [
            1_700_000_000_000,
            1 << 40,
            (1 << 52) - 1,
            -(1 << 40),
            1 - (1 << 52),
        ] {
            assert!(Number::read(i64::to_le_bytes(whole)).is(Number::Whole(whole)), "{whole}");
        }
        for real in [1e-300, f64::MIN_POSITIVE, f64::NEG_INFINITY, -1e-310] {
            assert!(Number::read(real.to_le_bytes()).is(Number::Real(real)), "{real}");
        }
    }
}
