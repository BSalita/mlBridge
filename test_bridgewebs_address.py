"""The BridgeWebs reader opens pages of BridgeWebs, also after a redirect."""
import io

import pytest
import requests

import mlBridgeBWLib as bw

PAGE = "https://www.bridgewebs.com/cgi-bin/bwoq/bw.cgi?pid=display_rank&event=20250526_1&club=irelandimps"


@pytest.fixture
def web(monkeypatch):
    """No network: {address: (status, headers, body)}, and the list of the addresses that were opened."""
    pages, opened = {}, []

    def send(session, request, **settings):
        opened.append(request.url)
        assert settings["allow_redirects"] is False
        status, headers, body = pages[request.url]
        response = requests.Response()
        response.status_code, response.url, response.raw = status, request.url, io.BytesIO(body)
        response.headers.update(headers)
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    return pages, opened


@pytest.mark.parametrize("address", [
    PAGE, "http://bridgewebs.com/cgi-bin/bwor/bw.cgi?club=x", "HTTPS://WWW.BridgeWebs.com:443/x", f"  {PAGE} ", "https://www2.bridgewebs.com/club/"])
def test_pages_of_bridgewebs(address):
    assert "bridgewebs.com" in bw.bridgewebs_address(address)


@pytest.mark.parametrize("address", [
    "", "irelandimps", "www.bridgewebs.com/x", "http://127.0.0.1/", "http://localhost:8080/bridgewebs.com", "https://example.com/?u=www.bridgewebs.com",
    "https://bridgewebs.com.example.com/", "https://notbridgewebs.com/", "https://www.bridgewebs.com@example.com/", "https://example.com\\@www.bridgewebs.com/",
    "https://www.bridgewebs.com:8080/", "https://www.bridgewebs.com:x/", "file://www.bridgewebs.com/x", "ftp://www.bridgewebs.com/x", "https://www.bridgewebs.com/\r\nHost: x",
    "http://[2001:db8::1%25www.bridgewebs.com]/"])
def test_other_addresses(address, web):
    with pytest.raises(ValueError):
        bw.bridgewebs_address(address)
    with pytest.raises(ValueError):         # the page shows the reason
        bw.BridgeWebResultsParser(address).get_all_results()
    assert web[1] == []


def test_a_redirect_inside_bridgewebs(web):
    pages, opened = web
    pages["http://bridgewebs.com/club?a=1"] = (301, {"Location": "https://www.bridgewebs.com/club?b=2"}, b"")
    pages["https://www.bridgewebs.com/club?b=2"] = (302, {"Location": "/new"}, b"")
    pages["https://www.bridgewebs.com/new"] = (200, {}, "Zoë".encode())
    assert bw.fetch_bridgewebs("http://bridgewebs.com/club", {"a": "1"}).decode() == "Zoë"
    assert opened == ["http://bridgewebs.com/club?a=1", "https://www.bridgewebs.com/club?b=2", "https://www.bridgewebs.com/new"]


@pytest.mark.parametrize("elsewhere", ["http://127.0.0.1:8501/", "https://example.com/", "//example.com/", "file:///x"])
def test_a_redirect_to_another_place(web, elsewhere):
    pages, opened = web
    pages[PAGE] = (302, {"Location": elsewhere}, b"")
    with pytest.raises(ValueError):
        bw.BridgeWebResultsParser(PAGE).get_all_results()
    assert opened == [PAGE]


def test_no_end_of_redirects_and_no_end_of_a_page(web, monkeypatch):
    pages, opened = web
    pages["https://www.bridgewebs.com/round"] = (302, {"Location": "/round"}, b"")
    with pytest.raises(ValueError, match="redirects"):
        bw.fetch_bridgewebs("https://www.bridgewebs.com/round")
    assert len(opened) == bw.MAX_REDIRECTS + 1
    monkeypatch.setattr(bw, "MAX_PAGE_BYTES", 1000)
    pages["https://www.bridgewebs.com/long"] = (200, {}, b"x" * 1001)
    with pytest.raises(ValueError, match="larger"):
        bw.fetch_bridgewebs("https://www.bridgewebs.com/long")


def test_the_deal_file_and_an_address_that_fails(web):
    pages, opened = web
    pages["https://www.bridgewebs.com/cgi-bin/bwoq/bw.cgi?pid=display_hands&msec=1&event=20250526_1&wd=1&club=irelandimps&deal_format=pbn"] = (200, {}, b'[Board "1"]')
    assert bw.read_pbn_file_from_url(PAGE) == '[Board "1"]'
    pages[PAGE] = (404, {}, b"")
    assert bw.BridgeWebResultsParser(PAGE).get_all_results() == {}


def test_letters_of_an_answer():
    assert bw._decoded("Zoë".encode()) == bw._decoded("Zoë".encode("cp1252")) == "Zoë"
