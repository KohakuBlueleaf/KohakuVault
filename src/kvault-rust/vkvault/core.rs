//! Core VectorKVault struct and initialization

use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rusqlite::Connection;

use crate::common::meta::{self, MetaTable};
use crate::common::opening::{Opening, Steps, Writing};
use crate::common::VaultError;
use crate::kv::values::Values;
use crate::vector_utils::{normalize_l2, py_to_vec_f32, vec_f32_to_blob, VectorType};
use crate::vkvault::metrics::SimilarityMetric;

/// What the vectors of a table are like
pub(crate) type Shape = (usize, SimilarityMetric, VectorType);

/// VectorKVault - Vector similarity search with arbitrary values
///
/// Uses sqlite-vec's vec0 virtual table for vector storage and search
pub struct VectorKVault {
    slot: Mutex<Option<Arc<Opening>>>,
    patience: Duration,
    pub(crate) read_only: bool,
    pub(crate) table: String,
    pub(crate) dimensions: usize,
    pub(crate) metric: SimilarityMetric,
    pub(crate) vector_type: VectorType,
    pub(crate) values: Values,
}

impl VectorKVault {
    pub(crate) fn ensure_writable(&self) -> PyResult<()> {
        if self.read_only {
            return Err(pyo3::exceptions::PyPermissionError::new_err("VectorKVault is read-only"));
        }
        Ok(())
    }

    pub(crate) fn opening(&self) -> Result<Arc<Opening>, VaultError> {
        self.slot.lock().clone().ok_or(VaultError::Closed)
    }

    /// Let go of the file, which closes with its last table
    pub(crate) fn close(&self) {
        let opening = self.slot.lock().take();
        drop(opening);
    }

    pub(crate) fn with_reader<T>(
        &self,
        operation: impl FnOnce(&Connection) -> Result<T, VaultError>,
    ) -> Result<T, VaultError> {
        self.opening()?.read(self.patience, true, operation)
    }

    pub(crate) fn write<T>(
        &self,
        operation: impl FnOnce(&Writing<'_>) -> Result<T, VaultError>,
    ) -> Result<T, VaultError> {
        self.opening()?
            .write(self.patience, Steps::Several, operation)
    }

    /// Check what the vectors are to be like
    pub(crate) fn shape(dimensions: usize, metric: &str, vector_type: &str) -> PyResult<Shape> {
        let metric = SimilarityMetric::from_str(metric).map_err(PyValueError::new_err)?;

        let vec_type = VectorType::from_str(vector_type).ok_or_else(|| {
            PyValueError::new_err(format!("Unknown vector type: {}", vector_type))
        })?;

        // Validate metric compatibility
        if !metric.is_compatible_with(vec_type) {
            return Err(PyValueError::new_err(format!(
                "Metric '{}' is not compatible with vector type '{}'",
                metric.to_str(),
                vec_type.to_str()
            )));
        }

        // Validate bit vector dimensions
        if vec_type == VectorType::Bit && !dimensions.is_multiple_of(8) {
            return Err(PyValueError::new_err(format!(
                "Bit vector dimensions must be divisible by 8, got {}",
                dimensions
            )));
        }

        if dimensions == 0 {
            return Err(PyValueError::new_err("dimensions must be positive"));
        }
        Ok((dimensions, metric, vec_type))
    }

    /// Create or open the table `table` of an opening
    pub(crate) fn new(
        opening: Arc<Opening>,
        patience: Duration,
        table: &str,
        (dimensions, metric, vector_type): Shape,
        compress: Option<bool>,
    ) -> PyResult<Self> {
        let compress = Self::prepare_tables(
            &opening,
            patience,
            table,
            (dimensions, metric, vector_type),
            compress,
        )?;
        Ok(Self {
            read_only: opening.is_read_only(),
            slot: Mutex::new(Some(opening)),
            patience,
            table: table.to_string(),
            dimensions,
            metric,
            vector_type,
            values: Values::new(compress),
        })
    }

    /// Create tables if they don't exist, and tell whether values are compressed
    fn prepare_tables(
        opening: &Opening,
        patience: Duration,
        table: &str,
        (dimensions, metric, vector_type): Shape,
        compress: Option<bool>,
    ) -> Result<bool, VaultError> {
        let values = format!("{table}_values");
        let (exist, marked) = opening.peek(patience, |conn| {
            Ok((
                MetaTable::has_tables(conn, &[table, &values])?,
                MetaTable::mark(conn, meta::COMPRESS_MARK, table)?.is_some(),
            ))
        })?;
        if opening.is_read_only() {
            opening.read(patience, false, |conn| {
                conn.prepare(&format!(
                    "SELECT v.vector, b.value FROM {table} v \
                     JOIN {values} b ON v.value_ref = b.id LIMIT 0"
                ))?;
                Ok::<_, VaultError>(())
            })?;
            return Ok(marked);
        }
        let compress = compress.unwrap_or(marked);
        if exist && compress == marked {
            return Ok(compress);
        }

        let vector_sql_type = match vector_type {
            VectorType::Float32 => format!("float[{dimensions}]"),
            VectorType::Int8 => format!("int8[{dimensions}]"),
            VectorType::Bit => format!("bit[{dimensions}]"),
        };
        opening.write(patience, Steps::Several, |writing| -> Result<(), VaultError> {
            // vec0 virtual table with value_ref metadata column
            writing.make(format!(
                "CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING vec0(
                    value_ref INTEGER,
                    vector {vector_sql_type} distance_metric={}
                );",
                metric.to_str()
            ))?;
            writing.make(format!(
                "CREATE TABLE IF NOT EXISTS {values} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    value BLOB NOT NULL
                );"
            ))?;
            if compress != marked {
                writing.make(meta::META_SQL.to_string())?;
                let value = compress.then_some("zlib");
                writing.make(MetaTable::mark_sql(meta::COMPRESS_MARK, table, value))?;
            }
            Ok(())
        })?;
        Ok(compress)
    }

    /// Prepare vector blob with validation
    pub(crate) fn prepare_vector_blob(&self, vector: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
        match self.vector_type {
            VectorType::Float32 => {
                let mut vec = py_to_vec_f32(vector)?;

                if vec.len() != self.dimensions {
                    return Err(PyValueError::new_err(format!(
                        "Expected {} dimensions, got {}",
                        self.dimensions,
                        vec.len()
                    )));
                }

                // Auto-normalize for cosine similarity
                if self.metric == SimilarityMetric::Cosine {
                    normalize_l2(&mut vec);
                }

                Ok(vec_f32_to_blob(&vec))
            }
            VectorType::Int8 => Err(PyValueError::new_err(
                "Int8 vectors not yet supported. Use float32 or implement quantization first."
                    .to_string(),
            )),
            VectorType::Bit => Err(PyValueError::new_err(
                "Bit vectors not yet supported. Use float32 or implement quantization first."
                    .to_string(),
            )),
        }
    }

    /// Get table information
    pub fn info(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("table", &self.table)?;
        dict.set_item("dimensions", self.dimensions)?;
        dict.set_item("metric", self.metric.to_str())?;
        dict.set_item("vector_type", self.vector_type.to_str())?;
        dict.set_item("count", py.allow_threads(|| self.count())?)?;

        Ok(dict.unbind())
    }

    /// Get total count of vectors
    pub fn count(&self) -> Result<i64, VaultError> {
        self.with_reader(|conn| {
            let sql = format!("SELECT COUNT(*) FROM {}", self.table);
            Ok(conn.query_row(&sql, [], |row| row.get(0))?)
        })
    }

    /// Check if ID exists
    pub fn exists(&self, id: i64) -> Result<bool, VaultError> {
        self.with_reader(|conn| {
            let sql = format!("SELECT EXISTS(SELECT 1 FROM {} WHERE rowid = ?1)", self.table);
            Ok(conn.query_row(&sql, [id], |row| row.get(0))?)
        })
    }
}
