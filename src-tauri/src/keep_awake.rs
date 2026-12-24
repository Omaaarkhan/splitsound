//! Keeps the computer from falling asleep while a split runs. A long split
//! on a laptop would otherwise stop as soon as the user walks away.
//!
//! macOS only for now: it has a tool for this. The screen may still turn off.

/// Prevents idle sleep until dropped. Does nothing where that isn't
/// supported or doesn't work.
pub(crate) struct KeepAwake {
    #[cfg(target_os = "macos")]
    caffeinate: Option<std::process::Child>,
}

impl KeepAwake {
    #[cfg(target_os = "macos")]
    pub fn start() -> Self {
        use std::process::{Command, Stdio};
        // `-w` ends it with this process, however that ends.
        let caffeinate = Command::new("/usr/bin/caffeinate")
            .args(["-i", "-w", &std::process::id().to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .inspect_err(|e| log::warn!("couldn't keep the computer awake: {e}"))
            .ok();
        KeepAwake { caffeinate }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn start() -> Self {
        KeepAwake {}
    }
}

#[cfg(target_os = "macos")]
impl Drop for KeepAwake {
    fn drop(&mut self) {
        if let Some(child) = &mut self.caffeinate {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn runs_until_dropped() {
        let awake = KeepAwake::start();
        let pid = awake.caffeinate.as_ref().unwrap().id() as libc::pid_t;
        // SAFETY: signal 0 only checks that the process exists.
        let exists = || unsafe { libc::kill(pid, 0) } == 0;
        assert!(exists());
        drop(awake);
        assert!(!exists());
    }
}
