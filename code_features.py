import os
import re
from collections import Counter

# ------------------ LANGUAGE DETECTION ------------------ #

SUPPORTED_LANGS = {
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".java": "java",
    ".py": "python",
}


def detect_language_from_path(path: str) -> str:
    _, ext = os.path.splitext(path)
    ext = ext.lower()
    if ext in SUPPORTED_LANGS:
        return SUPPORTED_LANGS[ext]
    raise ValueError(f"Unsupported file extension '{ext}' for path '{path}'.")


# ------------------ COMMENT REMOVAL ------------------ #

def remove_comments(code: str, lang: str) -> str:
    """
    Remove comments depending on language.
    """
    if lang in ("c", "cpp", "java"):
        # Remove /* ... */ comments
        code = re.sub(r'/\*.*?\*/', '', code, flags=re.DOTALL)
        # Remove // comments
        code = re.sub(r'//.*', '', code)
    elif lang == "python":
        # Remove triple-quoted strings (simplified docstring removal)
        code = re.sub(r'"""[\s\S]*?"""', '', code)
        code = re.sub(r"'''[\s\S]*?'''", '', code)
        # Remove # comments
        code = re.sub(r'#.*', '', code)
    else:
        # Fallback: just remove // and /* */ if unknown
        code = re.sub(r'/\*.*?\*/', '', code, flags=re.DOTALL)
        code = re.sub(r'//.*', '', code)

    # Normalize whitespace
    code = re.sub(r'\s+', ' ', code)
    return code.strip()


# ------------------ TOKENIZATION ------------------ #

TOKEN_PATTERN = r'[A-Za-z_][A-Za-z0-9_]*|==|!=|<=|>=|&&|\|\||[{}()\[\];,+\-*/%<>=]'


def tokenize(code: str):
    """
    Language-agnostic tokenization using a rough regex.
    Works reasonably for C/C++/Java/Python.
    """
    return re.findall(TOKEN_PATTERN, code)


# ------------------ KEYWORDS PER LANGUAGE ------------------ #

C_KEYWORDS = {
    'auto','break','case','char','const','continue','default','do','double','else',
    'enum','extern','float','for','goto','if','inline','int','long','register',
    'restrict','return','short','signed','sizeof','static','struct','switch',
    'typedef','union','unsigned','void','volatile','while'
}

CPP_KEYWORDS = C_KEYWORDS | {
    'bool','catch','class','const_cast','delete','explicit','false','friend',
    'mutable','namespace','new','operator','private','protected','public',
    'reinterpret_cast','static_cast','template','this','throw','true','try',
    'typeid','typename','using','virtual','wchar_t'
}

JAVA_KEYWORDS = {
    'abstract','assert','boolean','break','byte','case','catch','char','class',
    'const','continue','default','do','double','else','enum','extends','final',
    'finally','float','for','goto','if','implements','import','instanceof','int',
    'interface','long','native','new','package','private','protected','public',
    'return','short','static','strictfp','super','switch','synchronized','this',
    'throw','throws','transient','try','void','volatile','while'
}

PYTHON_KEYWORDS = {
    'False','None','True','and','as','assert','async','await','break','class',
    'continue','def','del','elif','else','except','finally','for','from','global',
    'if','import','in','is','lambda','nonlocal','not','or','pass','raise','return',
    'try','while','with','yield'
}


def get_keywords_for_lang(lang: str):
    if lang == "c":
        return C_KEYWORDS
    if lang == "cpp":
        return CPP_KEYWORDS
    if lang == "java":
        return JAVA_KEYWORDS
    if lang == "python":
        return PYTHON_KEYWORDS
    return set()


# ------------------ IDENTIFIER NORMALIZATION ------------------ #

def normalize_identifiers(tokens, lang: str):
    """
    Replace non-keyword identifiers with v1, v2, ...
    So 'i', 'j', 'sum' → v1, v2, v3 (order of appearance).
    """
    keywords = get_keywords_for_lang(lang)
    id_map = {}
    next_id = 1
    normalized = []

    for t in tokens:
        if re.match(r'[A-Za-z_][A-Za-z0-9_]*', t) and t not in keywords:
            if t not in id_map:
                id_map[t] = f'v{next_id}'
                next_id += 1
            normalized.append(id_map[t])
        else:
            normalized.append(t)
    return normalized


# ------------------ STRUCTURAL FEATURES ------------------ #

STRUCTURAL_KEYWORDS_COMMON = ['if', 'for', 'while', 'switch', 'return', 'def', 'class']


def extract_structural_features(tokens, lang: str):
    """
    Simple 'AST-like' structural features.
    - Count of if/for/while/switch/return/def/class
    - Rough nesting depth (via braces for C/CPP/Java; 0 for Python in this simple version)
    """
    from collections import Counter

    counts = Counter(t for t in tokens if t in STRUCTURAL_KEYWORDS_COMMON)

    max_depth = 0
    curr_depth = 0

    if lang in ("c", "cpp", "java"):
        # Use braces to estimate nesting depth
        for t in tokens:
            if t == '{':
                curr_depth += 1
                max_depth = max(max_depth, curr_depth)
            elif t == '}':
                curr_depth = max(0, curr_depth - 1)
    elif lang == "python":
        # For simplicity, we don't compute real indentation depth here.
        max_depth = 0

    features = {
        'num_if': counts['if'],
        'num_for': counts['for'],
        'num_while': counts['while'],
        'num_switch': counts['switch'],
        'num_return': counts['return'],
        'num_def': counts['def'],
        'num_class': counts['class'],
        'max_depth': max_depth,
    }
    return features


# ------------------ WRAPPER: FULL FEATURE EXTRACTION ------------------ #

def extract_code_features_from_path(path: str):
    """
    High-level function:
    path -> language -> cleaned code -> tokens -> features.
    """
    lang = detect_language_from_path(path)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw_code = f.read()

    cleaned = remove_comments(raw_code, lang)
    tokens = tokenize(cleaned)
    norm_tokens = normalize_identifiers(tokens, lang)

    token_seq = norm_tokens                      # sequence for LCS
    token_set = set(norm_tokens)                 # set for Jaccard
    token_freq = Counter(norm_tokens)            # freq for cosine
    structural_feats = extract_structural_features(norm_tokens, lang)

    return {
        'lang': lang,
        'token_seq': token_seq,
        'token_set': token_set,
        'token_freq': token_freq,
        'structural_feats': structural_feats,
    }
