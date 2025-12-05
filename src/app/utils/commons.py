# Converter utilities: arabic <-> roman, simple mayan ascii representation
ROMAN_MAP = [
    ('M',1000), ('CM',900), ('D',500), ('CD',400),
    ('C',100), ('XC',90), ('L',50), ('XL',40),
    ('X',10), ('IX',9), ('V',5), ('IV',4), ('I',1)
]

def arabic_to_roman(n: int) -> str:
    if n <= 0:
        return ''
    res = []
    num = n
    for sym, val in ROMAN_MAP:
        while num >= val:
            res.append(sym)
            num -= val
    return ''.join(res)

def roman_to_arabic(s: str) -> int:
    s = s.upper()
    i = 0
    num = 0
    vals = dict(ROMAN_MAP)
    # create lookup for single letters
    single = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}
    while i < len(s):
        if i+1 < len(s) and s[i:i+2] in vals:
            num += vals[s[i:i+2]]
            i += 2
        else:
            num += single.get(s[i],0)
            i += 1
    return num

def arabic_to_mayan(n: int) -> str:
    """Return a simple ASCII mayan representation using bars (-----) = 5 and dots (.) = 1 stacked lines from top (highest place).
    This is a simplified positional Mayan using base-20 for demonstration (supports 0..399).
    """
    if n < 0:
        raise ValueError('n must be non-negative')
    if n == 0:
        return '0 (shell)'
    parts = []
    v = n
    # two-digit base20: tens (20s) and units
    twenties = v // 20
    units = v % 20
    def render_group(x):
        bars = x // 5
        dots = x % 5
        line = ('-----'*bars) + ('.'*dots)
        return line if line else '0'
    if twenties > 0:
        parts.append(render_group(twenties))
    parts.append(render_group(units))
    return '\n'.join(parts)

def mayan_to_arabic(ascii_repr: str) -> int:
    """Parse the simplified ASCII mayan representation produced by arabic_to_mayan.
    Expects lines for each positional group (top to bottom).
    """ 
    lines = [l.strip() for l in ascii_repr.strip().splitlines() if l.strip()]
    if not lines:
        return 0
    if len(lines) == 1:
        # only units
        def parse_group(line):
            if line == '0': return 0
            bars = line.count('-----')
            dots = line.count('.')
            return bars*5 + dots
        return parse_group(lines[0])
    else:
        def parse_group(line):
            if line == '0': return 0
            bars = line.count('-----')
            dots = line.count('.')
            return bars*5 + dots
        # assume top is 20s and bottom is units
        twenties = parse_group(lines[0])
        units = parse_group(lines[1])
        return twenties*20 + units
    
def convert_number(number: int, system: str):
    system = system.lower()

    if system == "roman":
        return arabic_to_roman(number), ["Roman conversion steps..."]

    if system == "mayan":
        return arabic_to_mayan(number), ["Mayan conversion steps..."]

    raise ValueError("Unknown numeral system")

