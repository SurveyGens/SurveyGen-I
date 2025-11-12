import aiohttp
import aiofiles
import asyncio
import os
import re
import random
import time
import pandas as pd
from tqdm.asyncio import tqdm as tqdm_asyncio
from urllib.parse import urljoin
from typing import Dict
from aiolimiter import AsyncLimiter
from bs4 import BeautifulSoup

_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/112.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/112.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/112.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:99.0) Gecko/20100101 Firefox/99.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7; rv:99.0) Gecko/20100101 Firefox/99.0",
]

ARXIV_LIMITER = AsyncLimiter(1, 3)

class PDFDownloader:
    def __init__(self, save_dir="pdfs", arxiv_only=False):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.arxiv_only = arxiv_only

    def safe_filename(self, name: str) -> str:
        return "".join(c if c.isalnum() or c in "-_()[]{}." else "_" for c in name)[:100] + ".pdf"

    def extract_arxiv_id(self, url: str):
        match = re.search(r'arxiv\.org/(?:abs|pdf)/([0-9]+\.[0-9]+)(v\d+)?', url)
        return match.group(1) + (match.group(2) or "") if match else None

    def _random_headers(self) -> Dict[str, str]:
        headers = {
            "User-Agent": random.choice(_USER_AGENTS),
            "Accept-Language": random.choice(["en-US,en;q=0.9", "en-GB,en;q=0.8"]),
            "Accept-Encoding": "gzip, deflate, br",
            "Accept": random.choice([
                "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "application/json,text/plain,*/*"
            ]),
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-User": "?1",
            "Sec-Fetch-Dest": "document"
        }
        return headers

    async def download_arxiv_pdf(self, session, arxiv_id, filepath):
        export_url = f"https://export.arxiv.org/pdf/{arxiv_id}.pdf"
        # export_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        for attempt in range(3):
            try:
                async with ARXIV_LIMITER:
                    async with session.get(export_url, timeout=20) as r:
                        if r.status == 200 and r.content:
                            async with aiofiles.open(filepath, "wb") as f:
                                async for chunk in r.content.iter_chunked(8192):
                                    await f.write(chunk)
                            return True
            except Exception:
                await asyncio.sleep(1.5 * (attempt + 1))
        return False

    async def download_ieee(self, session, url, filepath):
        try:
            async with session.get(url, timeout=20) as r:
                html = await r.text()
                soup = BeautifulSoup(html, "html.parser")
                iframe = soup.find("iframe")
                if iframe and "src" in iframe.attrs:
                    pdf_url = iframe["src"]
                    if not pdf_url.startswith("http"):
                        pdf_url = f"https://ieeexplore.ieee.org{pdf_url}"
                    async with session.get(pdf_url, timeout=20) as pdf:
                        if pdf.status == 200:
                            async with aiofiles.open(filepath, "wb") as f:
                                async for chunk in pdf.content.iter_chunked(8192):
                                    await f.write(chunk)
                            return True
        except Exception:
            pass
        return False

    async def download_generic(self, session, url, filepath):
        try:
            async with session.get(url, timeout=20) as r:
                if r.status == 200:
                    async with aiofiles.open(filepath, "wb") as f:
                        async for chunk in r.content.iter_chunked(8192):
                            await f.write(chunk)
                    return True
        except Exception:
            pass
        return False

    async def process_row(self, session, row, i):
        url = str(row.get("pdf", "")).strip()
        title = str(row.get("title", f"paper_{i}")).strip()
        filename = self.safe_filename(title)
        filepath = os.path.join(self.save_dir, filename)
        if self.arxiv_only and "arxiv.org" not in url:
            return {"status": "skipped_non_arxiv", "file_path": ""}

        if not url or url.lower() == "no pdf":
            return {"status": "skipped", "file_path": ""}
        success = False
        if "arxiv.org" in url:
            arxiv_id = self.extract_arxiv_id(url)
            success = await self.download_arxiv_pdf(session, arxiv_id, filepath) if arxiv_id else False
        elif "ieeexplore.ieee.org" in url:
            success = await self.download_ieee(session, url, filepath)
        else:
            success = await self.download_generic(session, url, filepath)

        return {
            "paperId": row.get("paperId", f"paper_{i}"),
            "status": "downloaded" if success else "failed",
            "file_path": filepath if success else ""
        }

    async def process_csv(self, csv_path):
        df = pd.read_csv(csv_path)
        results = []
        async with aiohttp.ClientSession(headers=self._random_headers()) as session:
            tasks = [self.process_row(session, row, i) for i, row in df.iterrows()]
            for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks)):
                result = await coro
                results.append(result)
        return pd.DataFrame(results)