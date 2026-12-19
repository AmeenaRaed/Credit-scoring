from explain import OUTPUT_DIR, create_report, load_model
from preprocess import RANDOM_STATE, load_features, split_data

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model, feature_names = load_model()
    features = load_features()
    train, _, kaggle = split_data(features)

    defaulters = train[train["TARGET"] == 1]
    scores = model.predict_proba(defaulters[feature_names])[:, 1]
    correct_id = defaulters.index[scores.argmax()]
    wrong_id = defaulters.index[scores.argmin()]
    test_id = kaggle.sample(1, random_state=RANDOM_STATE).index[0]

    clients = [
        (correct_id, "client1_correct_train.html", "Train client. The model is CORRECT: a high score and the client defaulted."),
        (wrong_id, "client2_wrong_train.html", "Train client. The model is WRONG: a low score but the client defaulted."),
        (test_id, "client_test.html", "Kaggle test client. The real outcome is not public."),
    ]
    for client_id, file_name, note in clients:
        probability = create_report(client_id, features, model, feature_names, train, OUTPUT_DIR / file_name, note)
        print(f"{file_name}: client {client_id}, probability of default = {probability:.1%}")

if __name__ == "__main__":
    main()
