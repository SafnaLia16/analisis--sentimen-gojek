import re
corrections = {
    r'\bga\b': 'tidak', r'\bgak\b': 'tidak', r'\bgk\b': 'tidak', r'\bg\b': 'tidak',
    r'\btdk\b': 'tidak', r'\bngga\b': 'tidak', r'\bnggak\b': 'tidak',
    r'\bjek\b': 'gojek', r'\bgo food\b': 'gofood', r'\bgo pay\b': 'gopay',
    r'\bdrivernya\b': 'driver', r'\bdriver nya\b': 'driver',
    r'\baplikasinya\b': 'aplikasi', r'\baplikasi nya\b': 'aplikasi',
    r'\bpake\b': 'pakai', r'\bbgt\b': 'banget', r'\byg\b': 'yang',
    r'\bkalo\b': 'kalau', r'\btrimakasih\b': 'terima kasih', r'\bterimakasih\b': 'terima kasih',
}
def clean_text(text):  # identik dengan preprocessing di notebook
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    for pat, rep in corrections.items():
        text = re.sub(pat, rep, text)
    return re.sub(r'\s+', ' ', text).strip()
