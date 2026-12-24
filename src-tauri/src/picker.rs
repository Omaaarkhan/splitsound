//! Records the exact paths selected through the native picker, OS open events,
//! or native file drops. The asset protocol stays disabled.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rfd::FileDialog;
use serde::Deserialize;
use serde_json::{Value, json};
use tauri::plugin::{Builder, TauriPlugin};
use tauri::{Runtime, State, Window};

use crate::app::dunce_canonicalize;
use crate::ipc::{ErrorCode, IpcError, IpcResult};
use crate::util::lock;

#[derive(Default)]
struct StateSet {
    granted: HashSet<PathBuf>,
    /// Non-regular paths (such as folders) explicitly dropped onto the window
    /// by the user. Never grants read access; only lets `check` surface
    /// `UnsupportedFormat` ("That isn't a file SplitSound can open.") instead
    /// of a generic "Choose the file in SplitSound..." denial.
    dropped_non_files: HashSet<PathBuf>,
}

#[derive(Default)]
pub(crate) struct PickedPaths(Mutex<StateSet>);

impl PickedPaths {
    pub fn grant(&self, path: &Path, directory: bool) -> Option<PathBuf> {
        let path = dunce_canonicalize(path).ok()?;
        if !(if directory {
            path.is_dir()
        } else {
            path.is_file()
        }) {
            return None;
        }
        lock(&self.0).granted.insert(path.clone());
        Some(path)
    }

    /// Records a path delivered by a native OS drag-and-drop onto the window.
    /// Regular files are granted; directories and other non-files are noted
    /// only so the user gets a clear "not a file SplitSound can open" error.
    pub fn grant_dropped(&self, path: &Path) {
        let Ok(path) = dunce_canonicalize(path) else {
            return;
        };
        let mut set = lock(&self.0);
        if path.is_file() {
            set.granted.insert(path);
        } else {
            set.dropped_non_files.insert(path);
        }
    }

    pub fn check(&self, path: &str, directory: bool) -> IpcResult<PathBuf> {
        let deny = || {
            let message = if directory {
                "Choose the export folder in SplitSound first."
            } else {
                "Choose the file in SplitSound, drop it in the window, or open it from your file manager."
            };
            IpcError::new(ErrorCode::FileNotFound, message)
        };
        let path = Path::new(path);
        if !path.is_absolute() {
            return Err(deny());
        }
        let path = dunce_canonicalize(path).map_err(|_| deny())?;
        let set = lock(&self.0);
        if set.granted.contains(&path)
            && (if directory {
                path.is_dir()
            } else {
                path.is_file()
            })
        {
            Ok(path)
        } else if !directory && set.dropped_non_files.contains(&path) && !path.is_file() {
            Err(IpcError::new(
                ErrorCode::UnsupportedFormat,
                "That isn't a file SplitSound can open.",
            ))
        } else {
            Err(deny())
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct Options {
    title: Option<String>,
    directory: bool,
    multiple: bool,
    default_path: Option<String>,
    can_create_directories: Option<bool>,
    filters: Vec<Filter>,
}

#[derive(Deserialize)]
struct Filter {
    name: String,
    extensions: Vec<String>,
}

#[tauri::command]
async fn open<R: Runtime>(
    window: Window<R>,
    picked: State<'_, PickedPaths>,
    options: Options,
) -> IpcResult<Value> {
    let directory = options.directory;
    let multiple = options.multiple;
    let default_dir = options
        .default_path
        .as_deref()
        .and_then(|p| picked.check(p, true).ok());
    let title = options.title;
    let can_create = options.can_create_directories;
    let filters = options.filters;

    let run_dialog = move |parent: &Window<R>| -> Option<Vec<PathBuf>> {
        let mut dialog = FileDialog::new();
        #[cfg(any(target_os = "macos", windows))]
        {
            dialog = dialog.set_parent(parent);
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        let _ = parent;
        if let Some(title) = title {
            dialog = dialog.set_title(title);
        }
        if let Some(dir) = default_dir {
            dialog = dialog.set_directory(dir);
        }
        if let Some(can_create) = can_create {
            dialog = dialog.set_can_create_directories(can_create);
        }
        for filter in filters {
            let extensions: Vec<_> = filter.extensions.iter().map(String::as_str).collect();
            dialog = dialog.add_filter(filter.name, &extensions);
        }
        match (directory, multiple) {
            (true, true) => dialog.pick_folders(),
            (true, false) => dialog.pick_folder().map(|p| vec![p]),
            (false, true) => dialog.pick_files(),
            (false, false) => dialog.pick_file().map(|p| vec![p]),
        }
    };

    #[cfg(target_os = "macos")]
    let selection = {
        let (tx, rx) = std::sync::mpsc::channel();
        let win = window.clone();
        window
            .run_on_main_thread(move || {
                let _ = tx.send(run_dialog(&win));
            })
            .map_err(|_| IpcError::internal("Couldn't open the file picker."))?;
        tauri::async_runtime::spawn_blocking(move || rx.recv())
            .await
            .map_err(|_| IpcError::internal("Couldn't open the file picker."))?
            .map_err(|_| IpcError::internal("Couldn't open the file picker."))?
    };

    #[cfg(not(target_os = "macos"))]
    let selection = tauri::async_runtime::spawn_blocking(move || run_dialog(&window))
        .await
        .map_err(|_| IpcError::internal("Couldn't open the file picker."))?;

    let Some(selection) = selection else {
        return Ok(Value::Null);
    };
    let paths: Vec<_> = selection
        .into_iter()
        .filter_map(|p| picked.grant(&p, directory))
        .collect();
    Ok(if multiple {
        json!(paths)
    } else {
        json!(paths.first())
    })
}

/// Preserves the frontend's `plugin:dialog|open` API while granting only the
/// paths returned by the native picker. No other dialog IPC is exposed.
pub(crate) fn init<R: Runtime>() -> TauriPlugin<R> {
    Builder::new("dialog")
        // Without the attribute, packaged builds take `open` for an app command
        // that no capability allows and leave it out (`removeUnusedCommands`).
        .invoke_handler(tauri::generate_handler![
            #![plugin(dialog)]
            open
        ])
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropped_folder_reports_unsupported_without_granting_children() {
        let root = std::env::temp_dir().join(format!("ss-pick-{}", crate::util::new_session_id()));
        let dropped = root.join("album");
        let other = root.join("other");
        std::fs::create_dir_all(&dropped).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        let inside = dropped.join("track.wav");
        std::fs::write(&inside, b"hi").unwrap();

        let picked = PickedPaths::default();
        // Un-dropped directory is refused as not chosen/dropped.
        assert_eq!(
            picked
                .check(&other.to_string_lossy(), false)
                .unwrap_err()
                .code,
            ErrorCode::FileNotFound
        );
        // Dropping a directory yields UnsupportedFormat ("That isn't a file...").
        picked.grant_dropped(&dropped);
        let err = picked.check(&dropped.to_string_lossy(), false).unwrap_err();
        assert_eq!(err.code, ErrorCode::UnsupportedFormat);
        // Dropping the directory never grants access to files inside it or to
        // use it as an export directory.
        assert_eq!(
            picked
                .check(&inside.to_string_lossy(), false)
                .unwrap_err()
                .code,
            ErrorCode::FileNotFound
        );
        assert_eq!(
            picked
                .check(&dropped.to_string_lossy(), true)
                .unwrap_err()
                .code,
            ErrorCode::FileNotFound
        );
        // Dropping a regular file grants it.
        picked.grant_dropped(&inside);
        assert!(picked.check(&inside.to_string_lossy(), false).is_ok());

        std::fs::remove_dir_all(root).unwrap();
    }
}
