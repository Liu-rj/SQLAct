"""Signs in to websites with the `login` fields of their site configs.

The cookies of a signed-in browser are kept in a file, the login state, from which each task's browser starts. The file
of a task on two websites holds the cookies of both.
"""

from urllib.parse import urlsplit

from playwright.sync_api import Error, sync_playwright

TIMEOUT_MS = 30_000     # for each step of a login


class LoginError(RuntimeError):
    """The runner could not sign in to a website."""


def ensure_signed_in(state, sites):
    """Sign in to these websites and write the login state, unless the file is there and still valid."""
    for site in sites:
        if not site.login:
            raise LoginError(f"{state} is a login state for {site.name}, but {site.path} has no login fields")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        if state.is_file():
            if not (expired := [site.name for site in sites if not is_signed_in(browser, state, site)]):
                print(f"The login state is valid: {state}")
                return
            print(f"The login has expired on {', '.join(expired)}: {state}")
        state.parent.mkdir(parents=True, exist_ok=True)
        context = browser.new_context()
        for site in sites:
            sign_in(context.new_page(), site)
        context.storage_state(path=state)
        for site in sites:
            if not is_signed_in(browser, state, site):
                raise LoginError(f"Signed in to {site.name}, but {site.address(site.login.check)} shows the login form or "
                                 "leads to another page. Check the user name, the password and the field `check` in "
                                 f"{site.path}")
        print(f"Signed in to {', '.join(site.name for site in sites)}: {state}")


def sign_in(page, site):
    """Fill in and send the login form of a website."""
    login = site.login
    page.set_default_timeout(TIMEOUT_MS)
    step = f"open {site.address(login.page)}"
    try:
        page.goto(site.address(login.page))
        for name, value in (("username_field", login.username), ("password_field", login.password)):
            step = f"fill in {name}, {getattr(login, name)!r}"
            page.locator(getattr(login, name)).fill(value)
        step = f"click submit, {login.submit!r}"
        page.locator(login.submit).click()
        step = "get past the login form, which is still there. Are the user name and the password right?"
        page.locator(login.password_field).wait_for(state="hidden")
        page.wait_for_load_state()
    except Error as error:
        raise LoginError(f"Could not sign in to {site.name} with the login fields of {site.path}. The step that failed: "
                         f"{step}\n{error.message.splitlines()[0]}") from error


def is_signed_in(browser, state, site):
    """Whether the page that only signed-in users can open keeps its address and does not show the login form."""
    context = browser.new_context(storage_state=state)
    page, address = context.new_page(), site.address(site.login.check)
    page.goto(address)
    page.wait_for_timeout(1000)     # a script may still lead to the login page
    same_page = urlsplit(page.url).path.rstrip("/") == urlsplit(address).path.rstrip("/")
    signed_in = same_page and not page.locator(site.login.password_field).first.is_visible()
    context.close()
    return signed_in
