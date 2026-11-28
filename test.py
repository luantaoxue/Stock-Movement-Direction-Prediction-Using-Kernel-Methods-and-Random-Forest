import baostock as bs

lg = bs.login()
if lg.error_code != "0":
    raise RuntimeError(f"登录失败: {lg.error_msg}")

rs = bs.query_history_k_data_plus(
    "sh.600000",
    "date,code,open,high,low,close,volume",
    start_date="2025-01-01",
    end_date="2025-01-10",
    frequency="d",
    adjustflag="2",
)
rows = []
while rs.error_code == "0" and rs.next():
    rows.append(rs.get_row_data())

bs.logout()
print(rows[:3])