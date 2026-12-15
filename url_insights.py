"""Offline URL anatomy and heuristic brand resemblance; not a verdict."""
import ipaddress
import re
from difflib import SequenceMatcher
from urllib.parse import urlsplit
import tldextract

EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)
BRANDS = 'paypal.com google.com microsoft.com apple.com amazon.com facebook.com instagram.com netflix.com linkedin.com github.com leetcode.com whatsapp.com dropbox.com yahoo.com outlook.com office.com adobe.com spotify.com flipkart.com paytm.com phonepe.com onlinesbi.sbi icicibank.com hdfcbank.com axisbank.com'.split()
# Small illustrative mapping, not a comprehensive Unicode confusables database.
CONFUSABLES = str.maketrans({'а':'a','е':'e','о':'o','р':'p','с':'c','х':'x','у':'y','і':'i','ӏ':'l','ѕ':'s','Α':'a','ο':'o'})

def inspect_url(raw):
    raw = raw.strip()
    if not raw or len(raw) > 8192 or re.search(r'[\s\\\x00-\x1f\x7f]', raw):
        raise ValueError('Unsupported URL text.')
    p = urlsplit(raw if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', raw) else 'https://' + raw)
    if p.scheme not in ('http','https') or not p.hostname:
        raise ValueError('Only HTTP and HTTPS URLs are supported.')
    host = p.hostname.rstrip('.').lower()
    port = p.port
    try:
        ipaddress.ip_address(host)
        return dict(scheme=p.scheme, host=host, domain='', subdomain='', suffix='', path=p.path, query=p.query, fragment=p.fragment, port=port, userinfo=p.username is not None, match=None, ip=True)
    except ValueError:
        pass
    ascii_host = host.encode('idna').decode('ascii')
    if any(not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', label) for label in ascii_host.split('.')):
        raise ValueError('Invalid hostname.')
    e = EXTRACT(ascii_host)
    domain = e.top_domain_under_public_suffix
    label = e.domain
    try:
        decoded = label.encode('ascii').decode('idna')
    except UnicodeError:
        decoded = label
    skeleton = decoded.translate(CONFUSABLES).lower()
    match = None
    if domain and domain not in BRANDS:
        for brand in BRANDS:
            b = EXTRACT(brand).domain
            score = SequenceMatcher(None, skeleton, b).ratio()
            technique = None
            if decoded != skeleton and skeleton == b:
                technique = 'Possible Unicode lookalike'
            elif label == b:
                technique = 'Same brand label on a different suffix'
            elif len(b) >= 4 and (b in skeleton or brand in e.subdomain.split('.') or re.search(r'(?:^|\.)'+re.escape(brand)+r'(?:\.|$)', e.subdomain)):
                technique = 'Possible brand impersonation'
            elif len(b) >= 5 and score >= .8:
                technique = 'Possible spelling lookalike'
            if technique:
                rank = 1.0 if 'impersonation' in technique else score
                if match is None or rank > match['rank']:
                    match = dict(brand=brand, technique=technique, similarity=score, rank=rank)
    return dict(scheme=p.scheme, host=ascii_host, domain=domain, subdomain=e.subdomain, suffix=e.suffix, path=p.path, query=p.query, fragment=p.fragment, port=port, userinfo=p.username is not None, match=match, ip=False)
