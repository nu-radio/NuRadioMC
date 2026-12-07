fn main() {
    // link arguments of a Python extension module (e.g. "-undefined dynamic_lookup" on macOS)
    pyo3_build_config::add_extension_module_link_args();
}
