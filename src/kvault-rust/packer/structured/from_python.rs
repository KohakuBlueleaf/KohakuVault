//! Python objects as a format of serde takes them, without a copy in between.

use std::borrow::Cow;

use ciborium::tag::Captured;
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PyMapping,
    PySequence, PySet, PyString, PyTuple,
};
use serde::ser::{Error, SerializeMap, SerializeSeq};
use serde::{Serialize, Serializer};

/// CBOR's tags for whole numbers of any size.
pub(super) const BIG_POSITIVE: u64 = 2;
pub(super) const BIG_NEGATIVE: u64 = 3;

/// Which values are taken; all others are an error.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Forms {
    /// Those that releases before 1.4.1 read back: no bytes, and only text as keys.
    EveryRelease,
    /// All that MessagePack has a form for: whole numbers of up to 64 bits.
    MessagePack,
    /// All that CBOR has a form for.
    Cbor,
}

impl Forms {
    /// How deep lists and maps may lie in each other so that they can be read again.
    fn depth(self) -> usize {
        match self {
            Self::EveryRelease | Self::MessagePack => 1023,
            Self::Cbor => 256,
        }
    }
}

pub(super) struct FromPython<'a, 'py> {
    object: &'a Bound<'py, PyAny>,
    forms: Forms,
    /// Whether NaN and the infinities stay what they are, and do not become null.
    keep_nan: bool,
    /// How many more levels may follow.
    depth: usize,
}

struct Raw<'a>(&'a [u8]);

impl Serialize for Raw<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.0)
    }
}

impl<'a, 'py> FromPython<'a, 'py> {
    pub(super) fn new(object: &'a Bound<'py, PyAny>, forms: Forms, keep_nan: bool) -> Self {
        Self { object, forms, keep_nan, depth: forms.depth() }
    }

    /// What holds the values of this one.
    fn deeper<E: Error>(&self) -> Result<Self, E> {
        let depth = self.depth.checked_sub(1).ok_or_else(|| {
            E::custom(format!("more than {} lists and dicts in each other", self.forms.depth()))
        })?;
        Ok(Self { depth, ..*self })
    }

    fn of<'b>(&self, object: &'b Bound<'py, PyAny>) -> FromPython<'b, 'py> {
        FromPython { object, ..*self }
    }

    /// A key; one that is NaN is never null, which could be another key.
    fn key<'b>(&self, object: &'b Bound<'py, PyAny>) -> FromPython<'b, 'py> {
        FromPython { object, keep_nan: true, ..*self }
    }

    fn number<S: Serializer>(
        &self,
        number: &Bound<'py, PyInt>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match number.extract::<i64>() {
            Ok(number) if number < 0 => return serializer.serialize_i64(number),
            Ok(number) => return serializer.serialize_u64(number as u64),
            Err(_) => {}
        }
        if let Ok(number) = number.extract::<u64>() {
            return serializer.serialize_u64(number);
        }
        if self.forms != Forms::Cbor {
            return Err(S::Error::custom("MessagePack has no whole numbers beyond 64 bits"));
        }
        if let Ok(number) = number.extract::<i128>() {
            return serializer.serialize_i128(number);
        }
        let (tag, bytes) = big(number).map_err(S::Error::custom)?;
        Captured(Some(tag), Raw(bytes.as_bytes())).serialize(serializer)
    }

    fn items<S: Serializer>(
        &self,
        serializer: S,
        count: usize,
        items: impl Iterator<Item = PyResult<Bound<'py, PyAny>>>,
    ) -> Result<S::Ok, S::Error> {
        let inner = self.deeper()?;
        let mut list = serializer.serialize_seq(Some(count))?;
        for item in items {
            list.serialize_element(&inner.of(&item.map_err(S::Error::custom)?))?;
        }
        list.end()
    }

    fn entries<S: Serializer>(
        &self,
        serializer: S,
        entries: &[(Bound<'py, PyAny>, Bound<'py, PyAny>)],
    ) -> Result<S::Ok, S::Error> {
        let inner = self.deeper()?;
        let Some(names) = sorted_names(entries).map_err(S::Error::custom)? else {
            if self.forms == Forms::EveryRelease {
                return Err(S::Error::custom("a key is not text"));
            }
            let mut map = serializer.serialize_map(Some(entries.len()))?;
            for (key, value) in entries {
                map.serialize_entry(&inner.key(key), &inner.of(value))?;
            }
            return map.end();
        };
        let mut map = serializer.serialize_map(Some(names.len()))?;
        for (name, value) in names {
            map.serialize_entry(&*name, &inner.of(value))?;
        }
        map.end()
    }
}

/// The entries in the order of their names, the last one of each; `None` if a key is not
/// text.
#[allow(clippy::type_complexity)]
fn sorted_names<'a, 'py>(
    entries: &'a [(Bound<'py, PyAny>, Bound<'py, PyAny>)],
) -> PyResult<Option<Vec<(Cow<'a, str>, &'a Bound<'py, PyAny>)>>> {
    let mut names = Vec::with_capacity(entries.len());
    for (key, value) in entries {
        let Ok(key) = key.downcast::<PyString>() else {
            return Ok(None);
        };
        names.push((key.to_cow()?, value));
    }
    names.sort_by(|one, other| one.0.cmp(&other.0));
    names.dedup_by(|later, kept| {
        let same = later.0 == kept.0;
        if same {
            kept.1 = later.1;
        }
        same
    });
    Ok(Some(names))
}

/// A whole number beyond 128 bits as CBOR has it: its tag, and its bytes.
///
/// There are never less than 17: ciborium reads back 16 only up to `i128::MAX`.
fn big<'py>(number: &Bound<'py, PyInt>) -> PyResult<(u64, Bound<'py, PyBytes>)> {
    let negative = number.lt(0)?;
    let (tag, size) = match negative {
        true => (BIG_NEGATIVE, number.call_method0("__invert__")?),
        false => (BIG_POSITIVE, number.as_any().clone()),
    };
    let bits: usize = size.call_method0("bit_length")?.extract()?;
    let bytes = size.call_method1("to_bytes", (bits.div_ceil(8).max(17), "big"))?;
    Ok((tag, bytes.downcast_into::<PyBytes>()?))
}

impl Serialize for FromPython<'_, '_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let object = self.object;
        if object.is_none() {
            return serializer.serialize_unit();
        }
        if let Ok(value) = object.downcast::<PyBool>() {
            return serializer.serialize_bool(value.is_true());
        }
        if let Ok(value) = object.downcast::<PyInt>() {
            return self.number(value, serializer);
        }
        if let Ok(value) = object.downcast::<PyString>() {
            return serializer.serialize_str(&value.to_cow().map_err(S::Error::custom)?);
        }
        if let Ok(value) = object.downcast::<PyFloat>() {
            let value = value.value();
            return match value.is_finite() || self.keep_nan {
                true => serializer.serialize_f64(value),
                false => serializer.serialize_unit(),
            };
        }
        if let Ok(list) = object.downcast_exact::<PyList>() {
            let count = list.len();
            return self.items(serializer, count, (0..count).map(|place| list.get_item(place)));
        }
        if let Ok(tuple) = object.downcast_exact::<PyTuple>() {
            return self.items(serializer, tuple.len(), tuple.iter().map(Ok));
        }
        if let Ok(dict) = object.downcast_exact::<PyDict>() {
            return self.entries(serializer, &dict.iter().collect::<Vec<_>>());
        }

        let is_bytes = object.is_instance_of::<PyBytes>() || object.is_instance_of::<PyByteArray>();
        if is_bytes {
            if self.forms == Forms::EveryRelease {
                return Err(S::Error::custom("bytes"));
            }
            return match object.downcast::<PyBytes>() {
                Ok(bytes) => serializer.serialize_bytes(bytes.as_bytes()),
                Err(_) => {
                    let bytes: Vec<u8> = object.extract().map_err(S::Error::custom)?;
                    serializer.serialize_bytes(&bytes)
                }
            };
        }
        if object.is_instance_of::<PyFrozenSet>() || object.is_instance_of::<PySet>() {
            let items = object
                .try_iter()
                .and_then(Iterator::collect::<PyResult<Vec<_>>>)
                .map_err(S::Error::custom)?;
            return self.items(serializer, items.len(), items.into_iter().map(Ok));
        }
        // A dict is a mapping, whatever else its class says that it is.
        let sequence = object.downcast::<PySequence>().ok();
        if let Some(sequence) = sequence.filter(|_| !object.is_instance_of::<PyDict>()) {
            let count = sequence.len().map_err(S::Error::custom)?;
            return self.items(serializer, count, (0..count).map(|place| sequence.get_item(place)));
        }
        if let Ok(mapping) = object.downcast::<PyMapping>() {
            return self.entries(serializer, &pairs(mapping).map_err(S::Error::custom)?);
        }
        let class = object.get_type().qualname();
        let class = class.map_or_else(|_| "unknown".into(), |name| name.to_string());
        Err(S::Error::custom(format!("unsupported type {class}")))
    }
}

fn pairs<'py>(
    mapping: &Bound<'py, PyMapping>,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    let (keys, values) = (mapping.keys()?, mapping.values()?);
    (0..mapping.len()?)
        .map(|place| Ok((keys.get_item(place)?, values.get_item(place)?)))
        .collect()
}
