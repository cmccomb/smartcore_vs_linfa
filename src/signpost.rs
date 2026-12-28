use std::ffi::CString;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn benchmark_signpost_begin(label: *const std::ffi::c_char, iterations: u64) -> u64;
    fn benchmark_signpost_end(identifier: u64, label: *const std::ffi::c_char, iterations: u64);
}

pub fn operation_interval<T>(label: &str, iterations: u64, operation: impl FnOnce() -> T) -> T {
    let label = CString::new(label).expect("operation labels cannot contain NUL bytes");
    #[cfg(target_os = "macos")]
    let identifier = unsafe { benchmark_signpost_begin(label.as_ptr(), iterations) };

    let result = operation();

    #[cfg(target_os = "macos")]
    unsafe {
        benchmark_signpost_end(identifier, label.as_ptr(), iterations);
    }
    result
}
