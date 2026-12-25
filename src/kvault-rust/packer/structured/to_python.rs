//! Python objects from whatever a format of serde reads.

use std::fmt;

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use pyo3::IntoPyObjectExt;
use serde::de::{
    Deserialize, DeserializeSeed, Deserializer, EnumAccess, Error, MapAccess, SeqAccess,
    VariantAccess, Visitor,
};

use super::from_python::{BIG_NEGATIVE, BIG_POSITIVE};

/// Room made at once for the items a list says it has.
const ROOM: usize = 4096;

/// Makes the Python object of the next value.
#[derive(Clone, Copy)]
pub(super) struct ToPython<'py> {
    py: Python<'py>,
    /// Whether the object is a key, for which a list has to be a tuple.
    key: bool,
}

/// One whole value, for a format that does not take a [`ToPython`].
pub(super) struct Loaded(pub(super) PyObject);

impl<'de> Deserialize<'de> for Loaded {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Python::with_gil(|py| {
            let object = ToPython::new(py).deserialize(deserializer)?;
            Ok(Self(object.unbind()))
        })
    }
}

impl<'py> ToPython<'py> {
    pub(super) fn new(py: Python<'py>) -> Self {
        Self { py, key: false }
    }

    fn made<T, E: Error>(self, value: T) -> Result<Bound<'py, PyAny>, E>
    where
        T: IntoPyObject<'py>,
        T::Error: Into<PyErr>,
    {
        value
            .into_bound_py_any(self.py)
            .map_err(|error| E::custom(error))
    }
}

impl<'de, 'py> DeserializeSeed<'de> for ToPython<'py> {
    type Value = Bound<'py, PyAny>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de, 'py> Visitor<'de> for ToPython<'py> {
    type Value = Bound<'py, PyAny>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a value that Python has a type for")
    }

    fn visit_bool<E: Error>(self, value: bool) -> Result<Self::Value, E> {
        Ok(PyBool::new(self.py, value).to_owned().into_any())
    }

    fn visit_i64<E: Error>(self, value: i64) -> Result<Self::Value, E> {
        self.made(value)
    }

    fn visit_u64<E: Error>(self, value: u64) -> Result<Self::Value, E> {
        self.made(value)
    }

    fn visit_i128<E: Error>(self, value: i128) -> Result<Self::Value, E> {
        self.made(value)
    }

    fn visit_u128<E: Error>(self, value: u128) -> Result<Self::Value, E> {
        self.made(value)
    }

    fn visit_f64<E: Error>(self, value: f64) -> Result<Self::Value, E> {
        Ok(PyFloat::new(self.py, value).into_any())
    }

    fn visit_str<E: Error>(self, value: &str) -> Result<Self::Value, E> {
        Ok(PyString::new(self.py, value).into_any())
    }

    fn visit_bytes<E: Error>(self, value: &[u8]) -> Result<Self::Value, E> {
        Ok(PyBytes::new(self.py, value).into_any())
    }

    fn visit_unit<E: Error>(self) -> Result<Self::Value, E> {
        Ok(self.py.None().into_bound(self.py))
    }

    fn visit_none<E: Error>(self) -> Result<Self::Value, E> {
        self.visit_unit()
    }

    fn visit_some<D: Deserializer<'de>>(self, value: D) -> Result<Self::Value, D::Error> {
        self.deserialize(value)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<Self::Value, A::Error> {
        let mut list = Vec::with_capacity(items.size_hint().unwrap_or(0).min(ROOM));
        while let Some(item) = items.next_element_seed(self)? {
            list.push(item);
        }
        let made = match self.key {
            true => PyTuple::new(self.py, list).map(Bound::into_any),
            false => PyList::new(self.py, list).map(Bound::into_any),
        };
        made.map_err(A::Error::custom)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Self::Value, A::Error> {
        if self.key {
            return Err(A::Error::custom("a map is the key of another one"));
        }
        let dict = PyDict::new(self.py);
        while let Some(key) = entries.next_key_seed(Self { key: true, ..self })? {
            let value = entries.next_value_seed(self)?;
            dict.set_item(key, value).map_err(A::Error::custom)?;
        }
        Ok(dict.into_any())
    }

    /// A value with a tag of CBOR.
    fn visit_enum<A: EnumAccess<'de>>(self, value: A) -> Result<Self::Value, A::Error> {
        let (_, parts) = value.variant::<String>()?;
        parts.tuple_variant(2, Tagged(self))
    }
}

struct Tagged<'py>(ToPython<'py>);

impl<'de, 'py> Visitor<'de> for Tagged<'py> {
    type Value = Bound<'py, PyAny>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a tag and its value")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut parts: A) -> Result<Self::Value, A::Error> {
        let missing = || A::Error::custom("a tag without its value");
        let tag: u64 = parts.next_element()?.ok_or_else(missing)?;
        let value = parts.next_element_seed(self.0)?.ok_or_else(missing)?;
        match (tag, value.downcast_into::<PyBytes>()) {
            (BIG_POSITIVE | BIG_NEGATIVE, Ok(bytes)) => {
                whole(&bytes, tag == BIG_NEGATIVE).map_err(A::Error::custom)
            }
            _ => Err(A::Error::custom(format!("Python has no type for CBOR's tag {tag}"))),
        }
    }
}

fn whole<'py>(bytes: &Bound<'py, PyBytes>, negative: bool) -> PyResult<Bound<'py, PyAny>> {
    let int = bytes.py().get_type::<PyInt>();
    let number = int.call_method1("from_bytes", (bytes, "big"))?;
    match negative {
        true => number.call_method0("__invert__"),
        false => Ok(number),
    }
}
