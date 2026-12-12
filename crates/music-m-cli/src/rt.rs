//! Windows real-time scheduling for the frame loop.
//!
//! `music-m` has no window, so Windows files it under background work: as soon
//! as a foreground window is busy, the scheduler throttles it and the CPU
//! decoder goes from ~32 ms to ~60 ms per frame — measured, not guessed. That
//! is the whole reason a visible browser tab or GUI window made the
//! accompaniment stutter.
//!
//! Two knobs, neither of which needs administrator rights:
//!   * `HIGH_PRIORITY_CLASS` keeps the process out of the background pool;
//!   * MMCSS `"Pro Audio"` marks a thread as deadline-driven. From Windows 10
//!     2004 on, MMCSS threads also get Deadline QoS ("high performance to meet
//!     media deadlines"), which is what a 40 ms frame budget needs. GStreamer
//!     sets the same thing on its audio ringbuffer thread, noting that without
//!     it the thread "sometimes doesn't get scheduled for 200-300 ms".
//!
//! Power-plan changes (minimum processor state, core parking, C-states) are
//! left to the operator: they cost battery life and heat, so they are not
//! applied from here.

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetCurrentThread() -> *mut c_void;
        fn SetPriorityClass(process: *mut c_void, class: u32) -> i32;
        fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
    }

    #[link(name = "avrt")]
    unsafe extern "system" {
        fn AvSetMmThreadCharacteristicsW(task: *const u16, index: *mut u32) -> *mut c_void;
    }

    const HIGH_PRIORITY_CLASS: u32 = 0x0000_0080;
    const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;

    /// Raises this process above the background pool. Safe to call repeatedly.
    pub fn boost_process() -> bool {
        unsafe { SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) != 0 }
    }

    /// Marks the calling thread as MMCSS "Pro Audio". Returns false when the
    /// service is unavailable (MMCSS disabled by `SystemResponsiveness=100`).
    pub fn pro_audio_thread() -> bool {
        let task: Vec<u16> = "Pro Audio\0".encode_utf16().collect();
        let mut index = 0u32;
        let handle = unsafe { AvSetMmThreadCharacteristicsW(task.as_ptr(), &mut index) };
        if handle.is_null() {
            return false;
        }
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) != 0 };
        true
    }
}

#[cfg(not(windows))]
mod imp {
    pub fn boost_process() -> bool {
        false
    }
    pub fn pro_audio_thread() -> bool {
        false
    }
}

pub use imp::{boost_process, pro_audio_thread};
