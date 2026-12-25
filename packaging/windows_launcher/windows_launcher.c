/* SmartAI.exe: native, console-free Windows entry point.
 * Start the packaged Python bootstrap directly, never cmd.exe or a batch file.
 * Bootstrap performs private dependency setup silently and reports failures in
 * a native dialog with a local log. SmartAI.bat is still available for manual
 * troubleshooting. Resolve winget aliases to the actual executable folder.
 */
#define WIN32_LEAN_AND_MEAN
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#include <windows.h>
#include <string.h>
#include <wchar.h>

#define LONG_PATH 32768

static wchar_t module_path[LONG_PATH];
static wchar_t app_dir[LONG_PATH];
static wchar_t probe[LONG_PATH];
static wchar_t python_path[LONG_PATH];
static wchar_t command[LONG_PATH];

static int fail(const wchar_t *message) {
    MessageBoxW(NULL, message, L"Smart AI Studio", MB_OK | MB_ICONERROR);
    return 1;
}

static int file_exists(const wchar_t *path) {
    DWORD attributes = GetFileAttributesW(path);
    return attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY);
}

/* Resolve symbolic links (winget's command aliases) to this file's real folder. */
static int resolve_app_dir(void) {
    DWORD length = GetModuleFileNameW(NULL, module_path, LONG_PATH);
    if (length == 0 || length >= LONG_PATH) return 0;
    HANDLE file = CreateFileW(module_path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
    if (file != INVALID_HANDLE_VALUE) {
        DWORD resolved = GetFinalPathNameByHandleW(file, app_dir, LONG_PATH, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
        CloseHandle(file);
        if (resolved == 0 || resolved >= LONG_PATH) return 0;
    } else if (wcscpy_s(app_dir, LONG_PATH, module_path) != 0) {
        return 0;
    }
    /* GetFinalPathNameByHandleW returns \\?\C:\... or \\?\UNC\server\share\... */
    if (wcsncmp(app_dir, L"\\\\?\\UNC\\", 8) == 0) {
        memmove(app_dir + 2, app_dir + 8, (wcslen(app_dir + 8) + 1) * sizeof(wchar_t));
    } else if (wcsncmp(app_dir, L"\\\\?\\", 4) == 0) {
        memmove(app_dir, app_dir + 4, (wcslen(app_dir + 4) + 1) * sizeof(wchar_t));
    }
    wchar_t *slash = wcsrchr(app_dir, L'\\');
    if (!slash) return 0;
    *slash = L'\0';
    return 1;
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR arguments, int show) {
    (void)instance; (void)previous; (void)show;
    if (!resolve_app_dir()) return fail(L"Could not find the Smart AI Studio folder.");
    if (swprintf(python_path, LONG_PATH, L"%ls\\runtime\\python\\python.exe", app_dir) < 0 ||
        !file_exists(python_path))
        return fail(L"The packaged Python runtime is missing. Extract the complete Smart AI Studio package.");
    if (swprintf(probe, LONG_PATH, L"%ls\\bootstrap_runtime.py", app_dir) < 0 || !file_exists(probe))
        return fail(L"The Smart AI Studio bootstrap is missing. Extract the complete app again.");
    if (swprintf(command, LONG_PATH, L"\"%ls\" \"%ls\" --gui-launch %ls",
                 python_path, probe, arguments ? arguments : L"") < 0)
        return fail(L"The Smart AI Studio folder path is too long.");

    STARTUPINFOW startup;
    PROCESS_INFORMATION process;
    ZeroMemory(&startup, sizeof(startup));
    ZeroMemory(&process, sizeof(process));
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESHOWWINDOW;
    startup.wShowWindow = SW_HIDE;
    if (!CreateProcessW(python_path, command, NULL, NULL, FALSE,
                        CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT,
                        NULL, app_dir, &startup, &process))
        return fail(L"Windows could not start Smart AI Studio.");
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return 0;
}
