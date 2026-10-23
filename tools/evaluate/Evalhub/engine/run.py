"""EvalScope adapter 启动入口。"""
import uvicorn

if __name__ == "__main__":
    from app.config import PORT
    uvicorn.run("app.main:app", host="0.0.0.0", port=PORT)
