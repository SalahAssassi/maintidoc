"""Diagnostic : BGE-M3 sait-il relier une question de technicien au bon symptôme ?

Compare chaque question aux noms des symptômes du tableau d'incidents P008
(similarité cosinus) et affiche le classement. Aucune donnée n'est modifiée.
"""
import numpy as np
from langchain_ollama import OllamaEmbeddings

from config import settings

SYMPTOMES = [
    "Débit de la pompe trop faible",
    "Surcharge du moteur",
    "Pression trop élevée à la sortie de la pompe",
    "Température du palier trop élevée",
    "Fuites au niveau de la pompe",
    "Fuites trop importantes au niveau de la garniture d'arbre",
    "Marche irrégulière de la pompe",
    "Montée de température non autorisée dans la pompe",
]

# (question, symptômes attendus)
QUESTIONS = [
    ("La pompe ne débite pas ou fait du bruit : quelles causes et quels remèdes ?",
     {"Débit de la pompe trop faible", "Marche irrégulière de la pompe"}),
    ("Le palier de ma pompe Etanorm chauffe, que faire ?",
     {"Température du palier trop élevée"}),
    ("La pompe vibre beaucoup, pourquoi ?",
     {"Marche irrégulière de la pompe"}),
    ("Il y a de l'eau qui coule au niveau de l'arbre",
     {"Fuites trop importantes au niveau de la garniture d'arbre"}),
    ("Le moteur disjoncte, il consomme trop",
     {"Surcharge du moteur"}),
    ("La pression au refoulement est anormalement haute",
     {"Pression trop élevée à la sortie de la pompe"}),
]


def cosine(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    emb = OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_base_url)
    vecs_symptomes = emb.embed_documents(SYMPTOMES)
    reussis = 0
    for question, attendus in QUESTIONS:
        q = emb.embed_query(question)
        scores = sorted(
            ((cosine(q, v), nom) for v, nom in zip(vecs_symptomes, SYMPTOMES)),
            reverse=True,
        )
        ok = scores[0][1] in attendus
        reussis += ok
        print(f"\n{'OK ' if ok else 'KO '} {question}")
        for score, nom in scores[:4]:
            marque = "*" if nom in attendus else " "
            print(f"   {marque} {score:.3f}  {nom}")
    print(f"\nTop-1 correct : {reussis}/{len(QUESTIONS)}  (* = symptôme attendu)")


if __name__ == "__main__":
    main()
