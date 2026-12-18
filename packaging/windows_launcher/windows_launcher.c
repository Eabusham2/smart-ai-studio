/* SmartAI.exe: a native Windows entry point for the packaged app.
 *
 * It does exactly what SmartAI.vbs does, without Windows Script Host: start
 * SmartAI.bat from the app folder, hidden once the private Python environment
 * is ready and visible on a first launch that still has to prepare it. Package
 * managers (winget, Chocolatey, Scoop) need an .exe to link to, and a link or
 * shim may live in another folder, so the app folder is taken from the real
 * path of this executable, not from the path it was started through.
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

/* Same rule as SmartAI.vbs: hidden when either private environment is ready. */
static int environment_ready(void) {
    if (swprintf(probe, LONG_PATH, L"%ls\\runtime\\python\\.smartai-deps-ready", app_dir) < 0) return 0;
    if (file_exists(probe)) return 1;
    DWORD length = GetEnvironmentVariableW(L"LOCALAPPDATA", probe, LONG_PATH);
    if (length == 0 || length >= LONG_PATH) return 0;
    if (wcscat_s(probe, LONG_PATH, L"\\SmartAI\\python\\.smartai-deps-ready") != 0) return 0;
    return file_exists(probe);
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR arguments, int show) {
    (void)instance; (void)previous; (void)arguments; (void)show;
    if (!resolve_app_dir()) return fail(L"Could not find the Smart AI Studio folder.");
    if (swprintf(probe, LONG_PATH, L"%ls\\SmartAI.bat", app_dir) < 0 || !file_exists(probe))
        return fail(L"SmartAI.bat is missing next to SmartAI.exe. Extract the complete app again.");

    wchar_t cmd_exe[MAX_PATH];
    UINT system_length = GetSystemDirectoryW(cmd_exe, MAX_PATH);
    if (system_length == 0 || system_length >= MAX_PATH - 9 || wcscat_s(cmd_exe, MAX_PATH, L"\\cmd.exe") != 0)
        return fail(L"Could not find cmd.exe.");
    /* /s strips only the outer quotes, so a folder with spaces stays one path. */
    if (swprintf(command, LONG_PATH, L"\"%ls\" /d /s /c \"\"%ls\"\"", cmd_exe, probe) < 0)
        return fail(L"The Smart AI Studio folder path is too long.");

    STARTUPINFOW startup;
    PROCESS_INFORMATION process;
    ZeroMemory(&startup, sizeof(startup));
    ZeroMemory(&process, sizeof(process));
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESHOWWINDOW;
    startup.wShowWindow = environment_ready() ? SW_HIDE : SW_SHOWNORMAL;
    if (!CreateProcessW(cmd_exe, command, NULL, NULL, FALSE, CREATE_NEW_CONSOLE | CREATE_UNICODE_ENVIRONMENT,
                        NULL, app_dir, &startup, &process))
        return fail(L"Windows could not start SmartAI.bat.");
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return 0;
}
