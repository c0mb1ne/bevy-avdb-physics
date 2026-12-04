//! Concrete force types, one module per type (see PLAN.md for the port map).
//!
//! - [`spring`] — finite-stiffness distance constraint (C++ `spring.cpp`)
//! - [`joint`]  — ball-socket joint, infinite stiffness (C++ `joint.cpp`)
//! - [`manifold`] — contact manifold (C++ `manifold.cpp` + `collide.cpp`)
//!
//! Every type implements the [`Force`][crate::force::Force] trait so the
//! solver can drive all forces polymorphically through `Box<dyn Force>`.
pub mod spring;
pub mod joint;
pub mod manifold;
