"""Serve the local PanNuke parameter experiment dashboard."""
import argparse
import io
import json
import re
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as coco

from dashboard_engine import DEFAULT, RUNS, Engine
from prepare import DATA, EVIDENCE, ROOT


def serve(port):
    if not (RUNS/"cache/manifest.json").is_file():
        from dashboard_cache import main as prepare_cache
        prepare_cache()
    torch.set_num_threads(1)
    engine = Engine()
    static = {"/":("index.html","text/html"), "/app.js":("app.js","text/javascript"),
              "/style.css":("style.css","text/css")}

    @lru_cache(maxsize=64)
    def panel(run_id, tile, category):
        result = engine.get(run_id)["tiles"].get(tile)
        if result is None:
            raise FileNotFoundError
        target, gt = engine.ground[tile]
        path = DATA/(tile+".png")
        canvas = np.asarray(Image.open(path).convert("RGB")).copy() if path.is_file() else np.full((256,256,3),244,np.uint8)
        stat = result["classes"][category]
        for matched, item in zip(stat["hits"], (item for i,item in enumerate(gt) if target[i]==category), strict=True):
            contours, _ = cv2.findContours(coco.decode(item), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, (0,44,43), 3)
            cv2.drawContours(canvas, contours, -1, (92,255,188) if matched=="1" else (255,121,99), 1)
        stream = io.BytesIO()
        Image.fromarray(canvas).save(stream,format="PNG")
        return stream.getvalue()

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, content, kind):
            if isinstance(content,(dict,list)):
                content = json.dumps(content,ensure_ascii=False,allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(len(content)))
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            path = urlparse(self.path).path
            try:
                if path in static:
                    name, kind = static[path]
                    return self.send(200,(ROOT/"web"/name).read_bytes(),kind+"; charset=utf-8")
                if path == "/api/tuning":
                    report = EVIDENCE/"tuning/results.json"
                    data = json.loads(report.read_text()) if report.is_file() else None
                    return self.send(200, json.dumps(data).encode(), "application/json")
                if path == "/api/history":
                    return self.send(200,engine.recent(),"application/json")
                if path == "/api/defaults":
                    return self.send(200,DEFAULT,"application/json")
                hit = re.fullmatch(r"/api/run/([a-f0-9]{16})(/export)?",path)
                if hit:
                    item = engine.get(hit[1])
                    if hit[2]:
                        return self.send(200,item,"application/json")
                    return self.send(200,engine.run(item["parameters"]),"application/json")
                hit = re.fullmatch(r"/api/tile/([a-f0-9]{16})/(f3-[0-9]{4})(?:/([01])\.png)?",path)
                if hit:
                    if hit[3] is not None:
                        return self.send(200,panel(hit[1],hit[2],int(hit[3])),"image/png")
                    item = engine.get(hit[1])["tiles"].get(hit[2])
                    if item is None:
                        raise FileNotFoundError
                    return self.send(200,item,"application/json")
                raise FileNotFoundError
            except FileNotFoundError:
                self.send(404,{"error":"找不到该结果"},"application/json")

        def do_POST(self):
            if self.path != "/api/run":
                return self.send(404,{"error":"未知入口"},"application/json")
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                return self.send(403,{"error":"仅接受本地页面请求"},"application/json")
            try:
                size = int(self.headers.get("Content-Length","0"))
                if not 0 < size <= 4096 or self.headers.get_content_type() != "application/json":
                    raise ValueError("需要 JSON 格式的实验参数")
                result = engine.run(json.loads(self.rfile.read(size)))
                self.send(200,result,"application/json")
            except (ValueError, TypeError) as exc:
                self.send(400,{"error":str(exc)},"application/json")
            except (OSError, RuntimeError, AssertionError) as exc:
                self.log_error("Evaluation failed: %s",exc)
                self.send(500,{"error":"评测失败，请检查数据缓存及服务日志"},"application/json")

    with ThreadingHTTPServer(("127.0.0.1",port),Handler) as server:
        print(f"PanNuke dashboard http://127.0.0.1:{server.server_port}/",flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    serve(parser.parse_args().port)
