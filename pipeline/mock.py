"""
Mock 工具返回数据生成器
根据工具名和参数，返回符合 schema 的模拟数据
"""
import random
from faker import Faker

fake = Faker("zh_CN")


def mock_tool_result(tool_name: str, params: dict) -> dict:
    """根据工具名和参数生成模拟返回数据"""
    
    if tool_name == "search_email":
        return _mock_search_email(params)
    elif tool_name == "send_email":
        return _mock_send_email(params)
    elif tool_name == "create_calendar_event":
        return _mock_create_calendar(params)
    elif tool_name == "query_weather":
        return _mock_query_weather(params)
    elif tool_name == "book_hotel":
        return _mock_book_hotel(params)
    else:
        return {"status": "unknown_tool", "message": "Tool not found"}


def _mock_search_email(params: dict) -> dict:
    keyword = params.get("keyword", "未知主题")
    sender = params.get("sender", random.choice(["财务部", "人事部", "张总", "李经理", "系统通知"]))
    
    num_results = random.randint(1, 3)
    emails = []
    for i in range(num_results):
        emails.append({
            "id": f"eml_{fake.uuid4()[:8]}",
            "subject": f"关于{keyword}的通知" if i == 0 else f"Re: {keyword}相关事宜",
            "sender": sender if i == 0 else fake.name(),
            "date": fake.date_time_this_month().isoformat(),
            "snippet": f"这是关于{keyword}的邮件内容摘要..."
        })
    
    return {
        "total": num_results,
        "emails": emails
    }


def _mock_send_email(params: dict) -> dict:
    return {
        "status": "sent",
        "message_id": f"msg_{fake.uuid4()[:8]}",
        "to": params.get("to", ""),
        "sent_at": fake.date_time_this_month().isoformat()
    }


def _mock_create_calendar(params: dict) -> dict:
    return {
        "event_id": f"evt_{fake.uuid4()[:8]}",
        "title": params.get("title", "未命名日程"),
        "start_time": params.get("start_time", ""),
        "duration_minutes": params.get("duration_minutes", 60),
        "calendar_link": f"https://calendar.example.com/event/{fake.uuid4()[:8]}"
    }


def _mock_query_weather(params: dict) -> dict:
    city = params.get("city", "北京")
    date = params.get("date", "今天")
    
    weather_types = ["晴", "多云", "阴", "小雨", "中雨"]
    weather = random.choice(weather_types)
    
    return {
        "city": city,
        "date": date,
        "weather": weather,
        "temperature_high": random.randint(20, 35),
        "temperature_low": random.randint(10, 20),
        "humidity": random.randint(40, 90),
        "wind": random.choice(["东风2级", "北风3级", "微风"]),
        "suggestion": "记得带伞" if "雨" in weather else "适合出行"
    }


def _mock_book_hotel(params: dict) -> dict:
    city = params.get("city", "北京")
    price_max = params.get("price_max", 800)
    
    hotels = ["希尔顿", "万豪", "亚朵", "全季", "桔子水晶", "如家精选"]
    
    return {
        "booking_id": f"bk_{fake.uuid4()[:8]}",
        "hotel_name": f"{city}{random.choice(hotels)}",
        "city": city,
        "check_in": params.get("check_in", ""),
        "check_out": params.get("check_out", ""),
        "price_per_night": random.randint(price_max // 2, price_max),
        "status": "confirmed",
        "address": f"{city}{fake.street_address()}"
    }
