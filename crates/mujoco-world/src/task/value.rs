//! Values produced by task expressions: booleans and numbers, alone or in vectors.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Scalar {
    Bool(bool),
    Number(f64),
}

impl Scalar {
    pub fn number(self) -> f64 {
        match self {
            Self::Number(x) => x,
            Self::Bool(x) => f64::from(u8::from(x)),
        }
    }

    /// NumPy truthiness: nonzero numbers, including NaN, are true.
    pub fn truth(self) -> bool {
        match self {
            Self::Number(x) => x != 0.,
            Self::Bool(x) => x,
        }
    }
}

/// A scalar or a one-dimensional vector.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Value {
    Scalar(Scalar),
    Vector(Vec<Scalar>),
}

impl Value {
    pub fn number(x: f64) -> Self {
        Self::Scalar(Scalar::Number(x))
    }

    pub fn boolean(x: bool) -> Self {
        Self::Scalar(Scalar::Bool(x))
    }

    pub fn vector(xs: impl IntoIterator<Item = f64>) -> Self {
        Self::Vector(xs.into_iter().map(Scalar::Number).collect())
    }

    pub fn scalars(&self) -> &[Scalar] {
        match self {
            Self::Scalar(x) => std::slice::from_ref(x),
            Self::Vector(xs) => xs,
        }
    }

    pub fn numbers(&self) -> Vec<f64> {
        self.scalars().iter().map(|x| x.number()).collect()
    }

    pub fn len(&self) -> usize {
        self.scalars().len()
    }

    pub fn is_empty(&self) -> bool {
        self.scalars().is_empty()
    }
}
