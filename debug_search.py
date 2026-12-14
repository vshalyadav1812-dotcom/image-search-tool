from search_engine import ImageSearchEngine


def debug_search():
    print("Initializing engine...")
    engine = ImageSearchEngine()
    count = engine.collection.count()
    print(f"ChromaDB collection count: {count}")

    if count > 0:
        sample = engine.search("photo", top_k=3)
        for item in sample:
            print(f"- {item['score']:.4f} | year={item['year']} | {item['path']}")


if __name__ == "__main__":
    debug_search()
