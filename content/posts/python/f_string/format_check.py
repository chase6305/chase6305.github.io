count = 1425775850
assert f"{count:_}" == "1_425_775_850"
assert f"{count:,}" == "1,425,775,850"
value = 9876543210.5
assert f"{value:,.2f}" == "9,876,543,210.50"
assert f"{-1234.5:,.2f}" == "-1,234.50"
assert value == 9876543210.5  # 格式化没有改写原数值


item = "APPLE"
assert f"{item:_^15}" == "_____APPLE_____"
label = "价格："
assert f"{label:#>15}" == "#" * 12 + label  # label 是 3 个码点
assert f"{9.99:<8.2f}" == "9.99    "        # 保留末尾 4 个空格
assert f"{'long label':>3}" == "long label"  # 宽度是最小值，不截断
assert f"{'abcdef':.3}" == "abc"            # 字符串精度才会截断


from datetime import datetime, timedelta, timezone

utc_time = datetime(2025, 5, 3, 6, 30, 45, tzinfo=timezone.utc)
local_time = utc_time.astimezone(timezone(timedelta(hours=8)))
assert f"{local_time:%Y-%m-%d %H:%M:%S %z}" == "2025-05-03 14:30:45 +0800"
assert local_time.isoformat() == "2025-05-03T14:30:45+08:00"
assert utc_time == local_time  # 同一时刻，不同显示偏移


ratio = 0.35782
assert f"{ratio:.1%}" == "35.8%"
assert f"{-0.025:.1%}" == "-2.5%"

width, precision = 10, 3
value = 12.3456
assert f"{value:>{width}.{precision}f}" == "    12.346"
assert f"{{value}} = {value:.2f}" == "{value} = 12.35"


x, y = 5, 3
assert f"{x + y=}" == "x + y=8"
name = "chase"
assert f"{name=}" == "name='chase'"
text = "line1\nline2"
assert f"{text!r}" == "'line1\\nline2'"
assert f"{text!s}" == "line1\nline2"
