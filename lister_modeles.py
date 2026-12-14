"""Liste les modèles disponibles avec VOS clés (gemini, groq, mistral). Usage : python lister_modeles.py"""
import os
from pathlib import Path
import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / '.env')

def afficher(nom, url, headers, extraire):
    cle_ok = headers is not None
    if not cle_ok:
        print(f'\n== {nom} : clé absente dans .env, ignoré'); return
    r = requests.get(url, headers=headers, timeout=30)
    if not r.ok:
        print(f'\n== {nom} : erreur HTTP {r.status_code} {r.text[:150]}'); return
    print(f'\n== {nom}')
    for m in sorted(extraire(r.json())):
        print('  ', m)

g = os.getenv('GEMINI_API_KEY'); q = os.getenv('GROQ_API_KEY'); o = os.getenv('OPENROUTER_API_KEY')
afficher('GEMINI (valeur à mettre dans GEMINI_MODEL = nom sans "models/")',
         'https://generativelanguage.googleapis.com/v1beta/models?pageSize=200',
         {'x-goog-api-key': g} if g else None,
         lambda j: [x['name'].replace('models/', '') for x in j.get('models', [])
                    if 'generateContent' in x.get('supportedGenerationMethods', [])])
afficher('GROQ (GROQ_MODEL)', 'https://api.groq.com/openai/v1/models',
         {'Authorization': f'Bearer {q}'} if q else None, lambda j: [x['id'] for x in j.get('data', [])])
# OpenRouter : on ne garde que les modèles gratuits (prix 0) ; prendre un identifiant précis en ':free'
afficher('OPENROUTER, modèles gratuits (OPENROUTER_MODEL)', 'https://openrouter.ai/api/v1/models',
         {'Authorization': f'Bearer {o}'} if o else None,
         lambda j: [x['id'] for x in j.get('data', [])
                    if str(x.get('pricing', {}).get('prompt')) in ('0', '0.0') and str(x.get('pricing', {}).get('completion')) in ('0', '0.0')])
