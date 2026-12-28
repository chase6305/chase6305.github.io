#include <cassert>
#include <string>
#include <type_traits>

int main() {
    using Unit = std::remove_cv_t<std::remove_reference_t<decltype(u8"中"[0])>>;
#if defined(__cpp_char8_t)
    static_assert(std::is_same_v<Unit, char8_t>);
    std::u8string text = u8"中";
#else
    static_assert(std::is_same_v<Unit, char>);
    std::string text = u8"中";
#endif
    assert(text.size() == 3);  // UTF-8 code units，仍不是视觉宽度
}
