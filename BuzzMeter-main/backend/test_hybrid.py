from main import predict_hybrid, HybridInput

if __name__ == "__main__":
    inp = HybridInput(post_text="Hello world!", platform="TikTok", ml_score=60)
    print("Testing correct flow:")
    try:
        res = predict_hybrid(inp)
        print("Success:", res)
    except Exception as e:
        print("Error:", e)
