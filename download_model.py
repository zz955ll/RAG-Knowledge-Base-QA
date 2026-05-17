from modelscope.hub.snapshot_download import snapshot_download

snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
                  cache_dir='./models')