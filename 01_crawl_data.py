
import json
import os
import time

import feedparser
import requests
import wikipediaapi
from wikipediaapi.exceptions import WikiConnectionError
from tqdm import tqdm

import config

os.makedirs(config.DATA_DIR, exist_ok=True)

def get_wikipedia_client():
    return wikipediaapi.Wikipedia(
        user_agent="LLMProjectCrawler/1.0 (educational project)",
        language=config.WIKIPEDIA_LANGUAGE,
    )
def check_wikipedia_connectivity(wiki):
   
    try:
        page = wiki.page("Python (programming language)")
        if page.exists() and len(page.text.strip()) > 0:
            print("  Wikipedia connectivity check: OK")
            return True
        print("  [warn] Wikipedia responded but returned no content.")
        return False
    except Exception as e:
        print(f"  [error] Cannot reach Wikipedia: {type(e).__name__}: {e}")
        print("  This usually means the network you're running on blocks")
        print("  Wikipedia, or you have no internet access right now.")
        print("  Try: a different network, a VPN, or check a firewall/proxy setting.")
        return False

def crawl_wikipedia_random_articles(wiki, count, seen_titles, out_f):

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "LLMProjectCrawler/1.0 (educational project; contact: example@example.com)",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    random_api_url = "https://en.wikipedia.org/w/api.php"
    saved = 0
    consecutive_batch_failures = 0
    pbar = tqdm(total=count, desc="Crawling Wikipedia")

    while saved < count:
        if consecutive_batch_failures >= 5:
            print(
                "\n  [error] 5 batches in a row failed to reach Wikipedia. "
                "Stopping the Wikipedia crawl early instead of hanging."
            )
            print(
                f"  Saved {saved} Wikipedia articles before stopping. "
                "Check your internet connection / firewall and re-run this "
                "step later - it will pick up wherever your dataset already is."
            )
            break
        params = {
            "action": "query",
            "format": "json",
            "list": "random",
            "rnnamespace": 0,
            "rnlimit": 20,
        }
        try:
            resp = session.get(random_api_url, params=params, timeout=20)
            resp.raise_for_status()
            titles = [item["title"] for item in resp.json()["query"]["random"]]
            consecutive_batch_failures = 0
        except Exception as e:
            consecutive_batch_failures += 1
            print(f"  [warn] random title fetch failed ({consecutive_batch_failures}/5): {e}")
            time.sleep(2)
            continue

        for title in titles:
            if title in seen_titles:
                continue
            seen_titles.add(title)

            page = None
            text = ""
            for attempt in range(5):
                try:
                    page = wiki.page(title)
                    if not page.exists():
                        break
                    text = page.text.strip()
                    break
                except (WikiConnectionError, requests.exceptions.RequestException, OSError) as e:
                    print(f"  [warn] retrying Wikipedia page fetch for '{title}' ({attempt + 1}/5): {e}")
                    time.sleep(2 + attempt)

            if not page or not page.exists() or not text:
                continue
            if len(text) < config.MIN_ARTICLE_CHARS:
                continue

            record = {
                "source": "wikipedia",
                "title": page.title,
                "text": text,
                "url": page.fullurl,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            saved += 1
            pbar.update(1)

            if saved >= count:
                break

            time.sleep(config.CRAWL_REQUEST_DELAY_SECONDS)

    pbar.close()
    return saved


def crawl_news_rss(feeds, out_f, seen_titles):
    saved = 0
    session = requests.Session()
    session.headers.update({"User-Agent": "LLMProjectCrawler/1.0 (educational project)"})
    for feed_url in feeds:
        try:
            response = session.get(
                feed_url, timeout=config.NETWORK_REQUEST_TIMEOUT_SECONDS
            )
            response.raise_for_status()
            parsed = feedparser.parse(response.content)
        except Exception as e:
            print(f"  [warn] could not read feed {feed_url}: {type(e).__name__}: {e}")
            continue

        for entry in parsed.entries:
            title = getattr(entry, "title", None)
            summary = getattr(entry, "summary", "")
            link = getattr(entry, "link", "")
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)
            text = f"{title}\n\n{summary}".strip()
            if len(text) < 100:
                continue

            record = {"source": "news_rss", "title": title, "text": text, "url": link}
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            saved += 1
        time.sleep(config.CRAWL_REQUEST_DELAY_SECONDS)

    return saved


def main():
    print(f"Target dataset size: {config.TARGET_DOCUMENT_COUNT:,} documents")
    seen_titles = set()

    if config.OFFLINE_MODE:
        print("Offline mode enabled. Skipping web crawling.")
        return

    with open(config.RAW_DATA_PATH, "w", encoding="utf-8") as out_f:
        news_target = min(2000, config.TARGET_DOCUMENT_COUNT // 20)
        wiki_target = config.TARGET_DOCUMENT_COUNT - news_target

        print("\n[1/2] Crawling news RSS feeds...")
        news_saved = crawl_news_rss(config.NEWS_RSS_FEEDS, out_f, seen_titles)
        print(f"  Saved {news_saved} news articles.")

        print("\n[2/2] Crawling Wikipedia (this is the long step)...")
        wiki = get_wikipedia_client()
        if check_wikipedia_connectivity(wiki):
            wiki_saved = crawl_wikipedia_random_articles(
                wiki, wiki_target, seen_titles, out_f
            )
        else:
            print("  Skipping Wikipedia crawl - fix connectivity and re-run this step.")
            wiki_saved = 0
        print(f"  Saved {wiki_saved} Wikipedia articles.")

    total = news_saved + wiki_saved
    print(f"\nDone. Wrote {total:,} documents to {config.RAW_DATA_PATH}")


if __name__ == "__main__":
    main()
