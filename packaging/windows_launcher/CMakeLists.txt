# Builds SmartAI.exe, the native Windows entry point (see windows_launcher.c).
cmake_minimum_required(VERSION 3.16)
project(SmartAILauncher C)

add_executable(SmartAI WIN32 windows_launcher.c)
if(MSVC)
  # Static CRT: the launcher must start without any runtime installed.
  set_property(TARGET SmartAI PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
  # NMake/Ninja Debug builds use /RTC1, which cannot be combined with /O1.
  target_compile_options(SmartAI PRIVATE /W4 /WX $<$<CONFIG:Release>:/O1>)
else()
  target_compile_options(SmartAI PRIVATE -Wall -Wextra -Werror -O2 -municode)
  target_link_options(SmartAI PRIVATE -municode -static)
endif()
