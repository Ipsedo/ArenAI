command -v cmake >/dev/null 2>&1 || exit 0

cmake -P cmake/ArenaiFormat.cmake >/dev/null 2>&1
true
