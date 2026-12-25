//! Values that are stored smaller than they are.
//!
//! A compressed value has a header of version 2 with the encoding of what is inside, so
//! that a release that cannot read it says so ("Unsupported header version: 2") and does
//! not hand out compressed bytes. What is inside is what would have been stored.

// Without Python values are only read.
#![cfg_attr(not(feature = "python"), allow(dead_code))]

use std::borrow::Cow;
use std::io::{Read, Write};

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;

use super::header::{EncodingType, Header, HeaderFlags, HEADER_SIZE, MAGIC_K, MAGIC_Q};

const COMPRESSED_VERSION: u8 = 0x02;
const LEVEL: u32 = 3;
/// Shorter values are not worth it.
const LEAST: usize = 128;
/// A long value is tried on its beginning first.
const TRIED: usize = 64 << 10;
/// No value SQLite stores is longer.
const LONGEST: u64 = i32::MAX as u64;

fn deflate(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut encoder =
        ZlibEncoder::new(Vec::with_capacity(bytes.len() / 2), Compression::new(LEVEL));
    encoder.write_all(bytes).ok()?;
    encoder.finish().ok()
}

fn header(encoding: EncodingType) -> [u8; HEADER_SIZE] {
    let mut header = Header::with_flags(encoding, HeaderFlags::COMPRESSED);
    header.version = COMPRESSED_VERSION;
    header.encode()
}

pub(crate) fn is_compressed(stored: &[u8]) -> bool {
    stored.len() >= HEADER_SIZE
        && stored[0..2] == MAGIC_K
        && stored[2] == COMPRESSED_VERSION
        && stored[4] == HeaderFlags::COMPRESSED
        && stored[5..8] == [0, 0, 0]
        && stored[8..10] == MAGIC_Q
}

/// The compressed form of `stored`, or `stored` itself when that is not smaller.
pub(crate) fn compress(stored: Vec<u8>) -> Vec<u8> {
    if stored.len() < LEAST || is_compressed(&stored) {
        return stored;
    }
    let (encoding, inside) = match Header::decode(&stored) {
        Ok(Some(found)) if found.flags.as_u8() == HeaderFlags::NONE => {
            (found.encoding, &stored[HEADER_SIZE..])
        }
        _ => (EncodingType::Raw, stored.as_slice()),
    };
    // Pictures and archives do not get smaller; do not go through all of a long one.
    if inside.len() > 4 * TRIED
        && deflate(&inside[..TRIED]).is_none_or(|tried| tried.len() > TRIED / 20 * 19)
    {
        return stored;
    }
    match deflate(inside) {
        Some(small) if small.len() + HEADER_SIZE < stored.len() => {
            let mut result = Vec::with_capacity(HEADER_SIZE + small.len());
            result.extend_from_slice(&header(encoding));
            result.extend_from_slice(&small);
            result
        }
        _ => stored,
    }
}

/// What was given to [`compress`].
pub(crate) fn expand(stored: &[u8]) -> Result<Cow<'_, [u8]>, String> {
    if !is_compressed(stored) {
        return Ok(Cow::Borrowed(stored));
    }
    let encoding = EncodingType::from_u8(stored[3])
        .ok_or_else(|| format!("Unknown encoding type: {}", stored[3]))?;
    let mut result = Vec::with_capacity(stored.len() * 3);
    if encoding != EncodingType::Raw {
        result.extend_from_slice(&Header::new(encoding).encode());
    }
    let read = ZlibDecoder::new(&stored[HEADER_SIZE..])
        .take(LONGEST + 1)
        .read_to_end(&mut result)
        .map_err(|error| format!("Damaged compressed value: {error}"))?;
    if read as u64 > LONGEST {
        return Err("Damaged compressed value: it is longer than any value can be".into());
    }
    Ok(Cow::Owned(result))
}

/// The encoding that the header of `stored` names.
pub(crate) fn encoding_of(stored: &[u8]) -> Option<EncodingType> {
    if is_compressed(stored) {
        return EncodingType::from_u8(stored[3]);
    }
    Header::decode(stored)
        .ok()
        .flatten()
        .map(|header| header.encoding)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_comes_out_is_what_went_in() {
        let text = "the same words again ".repeat(200).into_bytes();
        let mut with_header = Header::new(EncodingType::MessagePack).encode().to_vec();
        with_header.extend_from_slice(&text);
        for (value, encoding) in [
            (text, EncodingType::Raw),
            (with_header, EncodingType::MessagePack),
        ] {
            let stored = compress(value.clone());
            assert!(stored.len() < value.len() / 4);
            assert_eq!(encoding_of(&stored), Some(encoding));
            assert_eq!(expand(&stored).unwrap(), value);
            // What release 1.3 does with it.
            assert_eq!(Header::decode(&stored).unwrap_err(), "Unsupported header version: 2");
        }
    }

    #[test]
    fn what_does_not_get_smaller_stays_as_it_is() {
        let mut state = 7u32;
        let noise: Vec<u8> = (0..300_000)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect();
        assert_eq!(compress(noise.clone()), noise);
        assert_eq!(compress(b"short".to_vec()), b"short");
    }

    #[test]
    fn a_damaged_value_is_an_error() {
        let mut stored = compress("again and ".repeat(100).into_bytes());
        stored.truncate(stored.len() / 2);
        assert!(expand(&stored).is_err());
    }
}
