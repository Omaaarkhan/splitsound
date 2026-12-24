//! Exporting must not need memory in proportion to the length of the song.
//! Lives in its own test binary because it replaces the global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use splitsound_core::export::{ExportFormat, export_mixdown_streaming};
use splitsound_core::progress::NoProgress;

static IN_USE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// The system allocator, keeping count of the bytes in use.
struct Counting;

// SAFETY: every call is passed on unchanged to the system allocator. The
// default `realloc` goes through `alloc` and `dealloc`, so it is counted too.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = IN_USE.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
        PEAK.fetch_max(now, Ordering::SeqCst);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        IN_USE.fetch_sub(layout.size(), Ordering::SeqCst);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn flac_export_memory_does_not_grow_with_the_song() {
    let dir = std::env::temp_dir().join(format!("splitsound-export-memory-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("long.flac");
    // Two minutes of a rough waveform, so that there is something to encode.
    let mut samples = vec![0f32; 2 * 120 * 44_100];
    let mut phase = 0u32;
    for s in &mut samples {
        phase = phase.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        *s = (phase >> 16) as f32 / 65_536.0 * 0.5 - 0.25;
    }

    let before = IN_USE.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    export_mixdown_streaming(
        &[(&samples, -3.0)],
        44_100,
        ExportFormat::Flac,
        &path,
        &NoProgress,
    )
    .unwrap();
    let used = PEAK.load(Ordering::SeqCst) - before;

    let size = std::fs::metadata(&path).unwrap().len();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(size > 10_000_000, "a big file was written: {size}");
    assert!(used < 4_000_000, "peak use while exporting: {used} bytes");
}
