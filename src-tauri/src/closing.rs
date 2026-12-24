//! Asks before the window closes, and the app with it, while a split or an
//! export is still running. On macOS, Quit in the app menu asks as well.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rfd::{AsyncMessageDialog, MessageButtons, MessageDialogResult, MessageLevel};
use tauri::{CloseRequestApi, Manager, Runtime, Window};

use crate::app::AppCore;

const QUIT: &str = "Quit";

#[cfg(target_os = "macos")]
const QUIT_ITEM: &str = "quit";

/// Set while the question is on screen, so that it is asked only once.
static ASKING: AtomicBool = AtomicBool::new(false);

/// The menu of the app, with a Quit that closes the window. The one macOS
/// provides ends the app at once, without a way to ask first.
#[cfg(target_os = "macos")]
pub(crate) fn menu<R: Runtime>(app: &tauri::AppHandle<R>) -> tauri::Result<tauri::menu::Menu<R>> {
    use tauri::menu::{Menu, MenuItem, MenuItemKind};

    let menu = Menu::default(app)?;
    let items = menu.items()?;
    if let Some(MenuItemKind::Submenu(app_menu)) = items.first()
        && let Some(MenuItemKind::Predefined(quit)) = app_menu.items()?.last()
    {
        let label = quit.text()?;
        app_menu.remove(quit)?;
        app_menu.append(&MenuItem::with_id(
            app,
            QUIT_ITEM,
            label,
            true,
            Some("Cmd+Q"),
        )?)?;
    }
    Ok(menu)
}

/// Quits from the menu: closes the main window, which asks if it has to.
#[cfg(target_os = "macos")]
pub(crate) fn on_menu_event<R: Runtime>(app: &tauri::AppHandle<R>, event: tauri::menu::MenuEvent) {
    if event.id() != QUIT_ITEM {
        return;
    }
    let Some(window) = app.get_webview_window(crate::MAIN_WINDOW) else {
        app.exit(0);
        return;
    };
    // The question is attached to the window, so that has to be visible.
    let _ = window.unminimize();
    if let Err(e) = window.close() {
        log::error!("couldn't close the window: {e}");
        app.exit(0);
    }
}

/// Handles a request to close the main window. Without work in progress the
/// window closes as usual.
pub(crate) fn on_close_requested<R: Runtime>(window: &Window<R>, api: &CloseRequestApi) {
    let busy = window
        .try_state::<Arc<AppCore>>()
        .is_some_and(|core| core.has_active_work());
    if !busy {
        return;
    }
    api.prevent_close();
    if ASKING.swap(true, Ordering::SeqCst) {
        return;
    }
    let window = window.clone();
    // This is called from inside the event loop, which has to go on running
    // while the question is open. Nothing here may wait for the answer.
    std::thread::spawn(move || {
        let quit = ask(&window);
        ASKING.store(false, Ordering::SeqCst);
        if quit {
            // Unlike `close`, this doesn't request permission again.
            if let Err(e) = window.destroy() {
                log::error!("couldn't close the window: {e}");
            }
        }
    });
}

/// Shows the question and waits for the answer. True to quit.
fn ask<R: Runtime>(window: &Window<R>) -> bool {
    let (tx, rx) = std::sync::mpsc::channel();
    let parent = window.clone();
    // The dialog has to be made on the main thread. It returns at once with
    // a future for the answer.
    let shown = window.run_on_main_thread(move || {
        let dialog = AsyncMessageDialog::new()
            .set_level(MessageLevel::Warning)
            .set_title("Quit SplitSound?")
            .set_description(
                "A split or an export is still running. It will be stopped if you quit.",
            )
            .set_buttons(MessageButtons::OkCancelCustom(QUIT.into(), "Cancel".into()));
        #[cfg(any(target_os = "macos", windows))]
        let dialog = dialog.set_parent(&parent);
        #[cfg(not(any(target_os = "macos", windows)))]
        let _ = parent;
        let _ = tx.send(dialog.show());
    });
    let answer = match (shown, rx.recv()) {
        (Ok(()), Ok(answer)) => tauri::async_runtime::block_on(answer),
        _ => {
            log::error!("couldn't ask before closing the window");
            return true;
        }
    };
    is_quit(&answer)
}

/// Windows shows its own OK and Cancel buttons instead of ours.
fn is_quit(answer: &MessageDialogResult) -> bool {
    match answer {
        MessageDialogResult::Ok => true,
        MessageDialogResult::Custom(label) => label == QUIT,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_quit_button_quits() {
        assert!(is_quit(&MessageDialogResult::Ok));
        assert!(is_quit(&MessageDialogResult::Custom("Quit".into())));
        assert!(!is_quit(&MessageDialogResult::Custom("Cancel".into())));
        assert!(!is_quit(&MessageDialogResult::Cancel));
    }
}
