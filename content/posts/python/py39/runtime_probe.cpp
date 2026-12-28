#include <Python.h>
#include <iostream>
#include <string_view>

int main() {
    std::cout << "main entered\n";
    const std::string_view runtime = Py_GetVersion();
    std::cout << "headers " << PY_VERSION << '\n'
              << "runtime " << runtime.substr(0, runtime.find(' ')) << '\n';
}
