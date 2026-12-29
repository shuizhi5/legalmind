"""数据库连接管理 - Tortoise ORM"""
from tortoise import Tortoise

from app.config import settings

async def init_db():
    db_url = settings.DATABASE_URL

    # Tortoise 使用 postgres:// 格式，而 .env 里写的是 postgresql://
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgres://")
    
    await Tortoise.init(
        db_url=db_url,
        modules={
            "models":[
                "app.models.user",
                "app.models.case",
                "app.models.chat",
                "app.models.document"
            ]
        },
        _enable_global_fallback=True,
        use_tz=False,  # Windows 下不设置时区避免报错
    )
    await Tortoise.generate_schemas(safe=True)

async def close_db():
    await Tortoise.close_connections()