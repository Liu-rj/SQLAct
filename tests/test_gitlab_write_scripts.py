"""GitLab table scripts (writes and reads) against a small fake GitLab REST API: every write carries the page's CSRF token (PUT as
POST + X-HTTP-Method-Override), people are found by username, full name or the first letters of their name,
and each write is confirmed on the page that shows it."""

import json
import re
from urllib.parse import parse_qs, unquote, urlsplit

import pyarrow as pa
import pytest
import requests

from sqlact.sql.catalog import Catalog
from sqlact.sql.config_loader import load_exploration_config
from sqlact.sql.contracts import ExecutionContext, ExecutionResult, MutationBatch
from sqlact.sql.endpoint_reader import EndpointReader
from sqlact.sql.endpoint_executor import EndpointSession
from sqlact.sql.mutation import execute_mutation

BASE = "http://gitlab.invalid:8023"
CATALOG = Catalog(load_exploration_config("table_specs/gitlab_config.json"))
USERS = [
    {"id": 1, "username": "byteblaze", "name": "Byte Blaze"},
    {"id": 2, "username": "lahwaacz", "name": "Jakub Klinkovský"},
    {"id": 3, "username": "jirutka", "name": "Jakub Jirutka"},
    {"id": 4, "username": "Roshanjossey", "name": "Roshan Jossy"},
    {"id": 5, "username": "vinta", "name": "Vinta Chen"},
]
TEMPLATES = [("plainhtml", "Pages/Plain HTML"), ("android", "Android"), ("nfplainhtml", "Netlify/Plain HTML")]


class FakeGitLab:
    def __init__(self):
        self.cookies = requests.cookies.RequestsCookieJar()
        self.calls, self.issues, self.members, self.projects, self.files = [], [], {}, {}, {}
        self.starred, self.merge_requests, self.groups, self.group_members = set(), [], {}, {}
        self.projects["byteblaze/dotfiles"] = {"id": 10, "name": "dotfiles", "path": "dotfiles",
                                               "path_with_namespace": "byteblaze/dotfiles", "default_branch": "main",
                                               "visibility": "private", "import_status": "none",
                                               "web_url": f"{BASE}/byteblaze/dotfiles"}
        self.files[(10, "LICENSE")] = "old"
        self.pending_imports = {}
        self.projects["a11yproject/a11yproject.com"] = {"id": 20, "name": "a11yproject.com", "path": "a11yproject.com",
                                                        "path_with_namespace": "a11yproject/a11yproject.com",
                                                        "default_branch": "main", "star_count": 21,
                                                        "web_url": f"{BASE}/a11yproject/a11yproject.com"}
        self.projects["primer/design"] = {"id": 30, "name": "design", "path": "design", "path_with_namespace": "primer/design",
                                          "default_branch": "main", "star_count": 21, "web_url": f"{BASE}/primer/design"}
        self.events = [{"project_id": 20, "action_name": "closed"}, {"project_id": 30, "action_name": "joined"}]

    def _response(self, status=200, body=None, url=""):
        r = requests.Response()
        r.status_code, r.url = status, url
        r._content = (body if isinstance(body, str) else json.dumps(body) if body is not None else "").encode()
        r.encoding = "utf-8"
        return r

    def _user(self, uid):
        return {**next(u for u in USERS if u["id"] == uid), "web_url": f"{BASE}/{next(u for u in USERS if u['id'] == uid)['username']}"}

    def _project(self, pid):
        return next(p for p in self.projects.values() if p["id"] == pid)

    def request(self, method, url, **kwargs):
        parts = urlsplit(url)
        path, query = unquote(parts.path), {k: v[0] for k, v in parse_qs(parts.query).items()}
        query.update(kwargs.get("params") or {})
        headers, body = kwargs.get("headers") or {}, kwargs.get("json") or {}
        if method == "POST" and headers.get("X-HTTP-Method-Override"):
            method = headers["X-HTTP-Method-Override"]
        self.calls.append((method, path))
        if method != "GET":
            assert headers.get("X-CSRF-Token") == "CSRF", "a write without the page's CSRF token is refused"
        if path == "/-/profile":
            return self._response(body='<meta name="csrf-token" content="CSRF">', url=url)
        if path == "/projects/new":
            options = "".join(f'<div class="template-option"><div class="description"><strong>{t}</strong></div>'
                              f'<input name="project[template_name]" type="radio" value="{v}"></div>' for v, t in TEMPLATES)
            return self._response(body=options, url=url)
        if path == "/api/v4/user":
            return self._response(body=self._user(1), url=url)
        if path == "/api/v4/users":
            if "username" in query:
                return self._response(body=[self._user(u["id"]) for u in USERS if u["username"].casefold() == query["username"].casefold()])
            text = query["search"].casefold()
            return self._response(body=[self._user(u["id"]) for u in USERS if text in u["name"].casefold() or text in u["username"].casefold()])
        match = re.fullmatch(r"/api/v4/projects/([^/]+/[^/]+)", path)
        if method == "GET" and match and match.group(1) in self.projects:
            return self._response(body=self.projects[match.group(1)], url=url)
        match = re.fullmatch(r"/api/v4/projects/(\d+)(/.*)?", path)
        if match:
            return self._project_api(method, int(match.group(1)), match.group(2) or "", query, body, url)
        if method == "GET" and path == "/api/v4/projects":
            listed = sorted(self.projects.values(), key=lambda p: p["id"])
            page = int(query.get("page", 1))
            return self._response(body=[{**p, "namespace": {"full_path": p["path_with_namespace"].split("/")[0]},
                                         "star_count": p.get("star_count", 0)} for p in listed[(page - 1) * 100:page * 100]])
        if path == "/byteblaze/dotfiles/-/graphs/gh-pages":
            return self._response(body=[{"author_name": "Vinta", "author_email": "v@x"},
                                        {"author_name": "Vinta Chen", "author_email": "v@x"},
                                        {"author_name": "Vinta Chen", "author_email": "v@x"}])
        if path == "/api/v4/users/1/starred_projects":
            return self._response(body=[{"web_url": p["web_url"]} for p in self.projects.values() if p["id"] in self.starred])
        if path == "/api/v4/users/1/events":
            return self._response(body=self.events if int(query.get("page", 1)) == 1 else [])
        if path == "/api/v4/users/1/projects":
            return self._response(body=[p for p in self.projects.values() if p["path_with_namespace"].startswith("byteblaze/")])
        if method == "POST" and path == "/api/v4/projects":
            pid = 100 + len(self.projects)
            record = {"id": pid, "name": body["name"], "path": body["path"], "path_with_namespace": f"byteblaze/{body['path']}",
                      "default_branch": "main", "visibility": body["visibility"], "web_url": f"{BASE}/byteblaze/{body['path']}",
                      "import_status": "scheduled" if body.get("template_name") else "none", "body": body}
            self.projects[record["path_with_namespace"]] = record
            return self._response(201, body=record, url=url)
        if path == "/api/v4/templates/licenses":
            return self._response(body=[{"key": "mit", "name": "MIT License", "nickname": None},
                                        {"key": "apache-2.0", "name": "Apache License 2.0", "nickname": None}])
        if path == "/api/v4/templates/licenses/mit":
            return self._response(body={"content": f"MIT License\nCopyright (c) {query['fullname']}\n"})
        if method == "GET" and path == "/api/v4/groups":
            return self._response(body=[{"full_path": g} for g in self.groups])
        if method == "POST" and path == "/api/v4/groups":
            gid = 500 + len(self.groups)
            self.groups[body["path"]] = {"id": gid, "full_path": body["path"], "web_url": f"{BASE}/groups/{body['path']}"}
            self.group_members[gid] = {}
            return self._response(201, body=self.groups[body["path"]])
        match = re.fullmatch(r"/api/v4/groups/(\d+|[\w-]+)(/members(?:/(\d+))?)?", path)
        if match:
            group = next(g for g in self.groups.values() if str(g["id"]) == match.group(1) or g["full_path"] == match.group(1))
            if not match.group(2):
                return self._response(body=group)
            return self._members(method, self.group_members[group["id"]], match.group(3), query, body)
        raise AssertionError(f"unexpected {method} {url}")

    def _members(self, method, table, uid, query, body):
        if method == "GET":
            return self._response(body=[{"id": i, "access_level": lvl, "username": self._user(i)["username"]}
                                        for i, lvl in table.items() if query["query"].casefold() in self._user(i)["username"].casefold()])
        if method == "POST":
            if body["user_id"] in table:
                return self._response(409, body={"message": "Member already exists"})
            table[body["user_id"]] = body["access_level"]
            return self._response(201, body={"id": body["user_id"]})
        table[int(uid)] = body["access_level"]
        return self._response(body={"id": int(uid)})

    def _project_api(self, method, pid, rest, query, body, url):
        record = self._project(pid)
        if rest == "" and method == "GET":
            if record.get("import_status") == "scheduled":
                record["import_status"] = "finished"  # the next poll sees the import done
                return self._response(body={**record, "import_status": "started"})
            return self._response(body=record)
        if rest == "/star":
            if pid in self.starred:
                return self._response(304)
            self.starred.add(pid)
            return self._response(201, body=record)
        if rest == "/starrers":
            return self._response(body=[{"user": self._user(1)}] if pid in self.starred else [])
        if rest == "/issues" and method == "GET":
            page = int(query.get("page", 1))
            listed = [{"web_url": f"{record['web_url']}/-/issues/{n}", "iid": n, "title": f"issue {n}",
                       "state": "opened" if n % 2 else "closed", "author": {"username": "byteblaze"},
                       "labels": ["bug"] if n == 150 else [], "created_at": "2023-01-01T00:00:00Z",
                       "updated_at": "2023-01-02T00:00:00Z", "user_notes_count": 0, "assignees": []}
                      for n in range(1, 151)]
            return self._response(body=listed[(page - 1) * 100:page * 100])
        if rest == "/labels":
            return self._response(body=[{"name": "help wanted", "description": "Help needed", "open_issues_count": 3}])
        if rest == "/issues" and method == "POST":
            issue = {"iid": len(self.issues) + 1, "title": body["title"], "due_date": body.get("due_date"),
                     "assignees": [self._user(i) for i in body.get("assignee_ids", [])[:1]],
                     "web_url": f"{record['web_url']}/-/issues/{len(self.issues) + 1}"}
            self.issues.append(issue)
            return self._response(201, body=issue)
        match = re.fullmatch(r"/issues/(\d+)", rest)
        if match:
            issue = self.issues[int(match.group(1)) - 1]
            if method == "PUT":
                issue["assignees"] = [self._user(i) for i in body.get("assignee_ids", [])[:1]]
                if "due_date" in body:
                    issue["due_date"] = body["due_date"]
            return self._response(body=issue)
        if rest == "/repository/contributors":
            return self._response(body=[{"name": "Vinta Chen", "email": "v@x", "commits": 414}])
        match = re.fullmatch(r"/members(?:/(\d+))?", rest)
        if match:
            return self._members(method, self.members.setdefault(pid, {}), match.group(1), query, body)
        if rest == "/repository/commits":
            return self._response(body=[{"title": "Initial commit"}])
        if rest == "/repository/tree":
            return self._response(body=[{"name": p, "path": p, "type": "blob"} for (i, p) in self.files if i == pid])
        match = re.fullmatch(r"/repository/files/(.+?)(/raw)?", rest)
        if match and match.group(2):
            return self._response(body=self.files[(pid, match.group(1))])
        if match and method in ("PUT", "POST"):
            self.files[(pid, match.group(1))] = body["content"]
            return self._response(200, body={"file_path": match.group(1)})
        if rest == "/repository/branches":
            return self._response(body=[{"name": n, "default": n == "main"} for n in ("main", "feature", "gh-pages", "feature/figure-block")
                                        if query.get("search", "") in n])
        if rest == "/merge_requests" and method == "GET":
            return self._response(body=[m for m in self.merge_requests if m["state"] == "opened"
                                        and m["source_branch"] == query["source_branch"] and m["target_branch"] == query["target_branch"]])
        if rest == "/merge_requests" and method == "POST":
            mr = {"iid": len(self.merge_requests) + 1, "state": "opened", "source_branch": body["source_branch"],
                  "target_branch": body["target_branch"], "reviewers": [self._user(i) for i in body.get("reviewer_ids", [])],
                  "assignees": [], "web_url": f"{record['web_url']}/-/merge_requests/{len(self.merge_requests) + 1}"}
            self.merge_requests.append(mr)
            return self._response(201, body=mr)
        match = re.fullmatch(r"/merge_requests/(\d+)", rest)
        if match:
            mr = self.merge_requests[int(match.group(1)) - 1]
            if method == "PUT":
                mr["reviewers"] = [self._user(i) for i in body.get("reviewer_ids", [])]
            return self._response(body=mr)
        raise AssertionError(f"unexpected {method} project {pid}{rest}")


def insert(table, **values):
    return MutationBatch("INSERT", table, pa.table({k: [v] for k, v in values.items()}), {}, {k: k for k in values})


def write(site, batch, monkeypatch, unfinished=None):
    session = EndpointSession(BASE, None)
    session.http = site
    context = ExecutionContext()
    from sqlact.sql import table_scripts

    real = getattr(table_scripts.run_write_script, "real", table_scripts.run_write_script)   # the script runner itself

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        if out[1]:
            if unfinished is None:
                pytest.fail("the script should finish every row")
            unfinished.append(out[2])
        return out

    spy.real = real
    monkeypatch.setattr(table_scripts, "run_write_script", spy)

    env = type("Env", (), {"config": {}})()
    result = execute_mutation(batch, CATALOG, session, env, context)
    return result, context


def landing(context):
    return [r["landing_url"] for r in context.mutation_receipts]


def test_an_issue_gets_its_assignee_by_full_name_and_its_due_date(monkeypatch):
    site = FakeGitLab()
    result, context = write(site, insert("issues", project_page_url=f"{BASE}/byteblaze/dotfiles", title="401 bad gateway",
                                         description=None, assignee="Roshan Jossy", due_date="2030-12-31"), monkeypatch)
    assert result.status == "complete"
    assert site.issues[0]["assignees"][0]["username"] == "Roshanjossey" and site.issues[0]["due_date"] == "2030-12-31"
    assert landing(context) == [f"{BASE}/byteblaze/dotfiles/-/issues/1"]


def test_two_assignees_on_gitlab_ce_go_to_the_agent(monkeypatch):
    site, calls = FakeGitLab(), []
    write(site, insert("issues", project_page_url=f"{BASE}/byteblaze/dotfiles", title="t", description=None,
                       assignee="me and vinta", due_date=None), monkeypatch, calls)
    assert calls and not site.issues  # refused before any issue is created


def test_members_are_found_by_name_prefix_and_an_existing_role_is_changed(monkeypatch):
    site = FakeGitLab()
    result, context = write(site, insert("project_members", project_page_url=f"{BASE}/byteblaze/dotfiles",
                                         username="Jakub K", role="Guest"), monkeypatch)
    assert result.status == "complete" and site.members[10] == {2: 10}
    assert landing(context) == [f"{BASE}/byteblaze/dotfiles/-/project_members"]
    write(site, insert("project_members", project_page_url=f"{BASE}/byteblaze/dotfiles", username="lahwaacz",
                       role="maintainer"), monkeypatch)
    assert site.members[10] == {2: 40} and ("PUT", "/api/v4/projects/10/members/2") in site.calls


def test_starring_an_already_starred_project_is_confirmed_without_a_second_star(monkeypatch):
    site = FakeGitLab()
    site.starred.add(10)
    result, context = write(site, insert("stars", project_page_url=f"{BASE}/byteblaze/dotfiles"), monkeypatch)
    assert result.status == "complete" and landing(context) == [f"{BASE}/byteblaze/dotfiles"]


def test_a_project_from_a_template_named_by_one_word_waits_for_its_import(monkeypatch):
    site = FakeGitLab()
    result, context = write(site, insert("projects", name="web_agent_index", visibility="private", template="HTML",
                                         description=None), monkeypatch)
    created = site.projects["byteblaze/web_agent_index"]
    assert result.status == "complete" and created["body"]["template_name"] == "plainhtml"
    assert landing(context) == [f"{BASE}/byteblaze/web_agent_index"]
    write(site, insert("projects", name="planner", visibility="private", template="blank", description=None), monkeypatch)
    assert site.projects["byteblaze/planner"]["body"]["initialize_with_readme"] is True


def test_a_license_file_gets_gitlabs_license_template_text(monkeypatch):
    site = FakeGitLab()
    batch = MutationBatch("UPDATE", "repository_files",
                          pa.table({"old_project_page_url": [f"{BASE}/byteblaze/dotfiles"], "old_file_path": ["LICENSE"],
                                    "old_branch": ["main"], "new_license_template": ["MIT"]}),
                          {"project_page_url": "old_project_page_url", "file_path": "old_file_path", "branch": "old_branch"},
                          {"license_template": "new_license_template"})
    result, context = write(site, batch, monkeypatch)
    assert result.status == "complete" and site.files[(10, "LICENSE")] == "MIT License\nCopyright (c) Byte Blaze\n"
    assert ("PUT", "/api/v4/projects/10/repository/files/LICENSE") in site.calls
    assert landing(context) == [f"{BASE}/byteblaze/dotfiles/-/blob/main/LICENSE"]


def test_a_group_member_listed_twice_is_added_once(monkeypatch):
    site = FakeGitLab()
    write(site, insert("groups", name="n-lab", path=None, visibility=None), monkeypatch)
    batch = MutationBatch("INSERT", "group_members",
                          pa.table({"group_page_url": [f"{BASE}/groups/n-lab"] * 2, "username": ["vinta", "vinta"],
                                    "role": [None, None]}), {}, {"group_page_url": "group_page_url", "username": "username", "role": "role"})
    result, context = write(site, batch, monkeypatch)
    assert result.status == "complete" and site.group_members[500] == {5: 10}
    assert landing(context) == [f"{BASE}/groups/n-lab/-/group_members"] * 2


def test_an_open_merge_request_for_the_same_branches_gets_the_reviewer_instead_of_a_duplicate(monkeypatch):
    site = FakeGitLab()
    site.merge_requests.append({"iid": 1, "state": "opened", "source_branch": "feature", "target_branch": "main",
                                "reviewers": [], "assignees": [], "web_url": f"{BASE}/byteblaze/dotfiles/-/merge_requests/1"})
    result, context = write(site, insert("merge_requests", project_page_url=f"{BASE}/byteblaze/dotfiles", source_branch="feature",
                                         target_branch="main", title=None, reviewer="myself", assignee=None, description=None), monkeypatch)
    assert result.status == "complete" and len(site.merge_requests) == 1
    assert site.merge_requests[0]["reviewers"][0]["username"] == "byteblaze"
    assert landing(context) == [f"{BASE}/byteblaze/dotfiles/-/merge_requests/1"]


def read(site, table, sql, monkeypatch):
    import duckdb
    import sqlglot
    from sqlact.sql.read_planner import plan_read
    session = EndpointSession(BASE, None)
    session.http = site
    context = ExecutionContext(read_only=True)
    conn = duckdb.connect()
    plan = plan_read(table, sqlglot.parse_one(sql, read="duckdb"), CATALOG, conn)
    from sqlact.sql.relational import replay_read
    result = EndpointReader(context).execute_read(plan, CATALOG, conn, session)
    return replay_read(conn, plan, result.relation).data.to_pylist()


def test_contributed_projects_are_my_own_and_those_my_events_show_work_on(monkeypatch):
    site = FakeGitLab()
    rows = read(site, "contributed_projects", "SELECT project_path FROM contributed_projects ORDER BY project_path", monkeypatch)
    # dotfiles is mine; a11yproject.com has a closed MR of mine; joining primer/design is not a contribution.
    assert [r["project_path"] for r in rows] == ["a11yproject/a11yproject.com", "byteblaze/dotfiles"]


def test_repository_files_list_the_root_files_so_sql_can_match_a_license_name(monkeypatch):
    site = FakeGitLab()
    site.files[(10, "LICENSE.txt")] = site.files.pop((10, "LICENSE"))
    rows = read(site, "repository_files", f"SELECT file_path, content FROM repository_files WHERE "
                f"project_page_url = '{BASE}/byteblaze/dotfiles' AND file_path ILIKE 'LICENSE%'", monkeypatch)
    assert rows == [{"file_path": "LICENSE.txt", "content": "old"}]


def test_a_license_insert_rewrites_the_existing_license_file_or_creates_license(monkeypatch):
    site = FakeGitLab()
    site.files[(10, "LICENSE.txt")] = site.files.pop((10, "LICENSE"))
    result, context = write(site, insert("repository_files", project_page_url=f"{BASE}/byteblaze/dotfiles", file_path="LICENSE",
                                         branch=None, content=None, license_template="mit"), monkeypatch)
    assert result.status == "complete" and site.files[(10, "LICENSE.txt")].startswith("MIT License")
    assert (10, "LICENSE") not in site.files and landing(context) == [f"{BASE}/byteblaze/dotfiles/-/blob/main/LICENSE.txt"]
    del site.files[(10, "LICENSE.txt")]
    write(site, insert("repository_files", project_page_url=f"{BASE}/byteblaze/dotfiles", file_path="LICENSE",
                       branch=None, content=None, license_template="MIT License"), monkeypatch)
    assert site.files[(10, "LICENSE")].startswith("MIT License") and ("POST", "/api/v4/projects/10/repository/files/LICENSE") in site.calls



def test_issues_are_read_completely_across_api_pages(monkeypatch):
    site = FakeGitLab()
    rows = read(site, "issues", f"SELECT issue_number, labels FROM issues WHERE project_page_url = "
                f"'{BASE}/byteblaze/dotfiles' AND labels LIKE '%bug%'", monkeypatch)
    assert rows == [{"issue_number": 150, "labels": "bug"}]
    assert site.calls.count(("GET", "/api/v4/projects/10/issues")) == 2


def test_a_label_gives_its_filtered_issue_list_and_none_lists_issues_without_labels(monkeypatch):
    site = FakeGitLab()
    rows = read(site, "labels", f"SELECT name, issues_page_url FROM labels WHERE project_page_url = "
                f"'{BASE}/byteblaze/dotfiles' ORDER BY name", monkeypatch)
    assert rows == [{"name": "None", "issues_page_url": f"{BASE}/byteblaze/dotfiles/-/issues/?label_name[]=None"},
                    {"name": "help wanted", "issues_page_url": f"{BASE}/byteblaze/dotfiles/-/issues/?label_name[]=help%20wanted"}]


@pytest.mark.parametrize("existing,written", [("LICENSE.txt", "LICENSE.txt"), (None, "LICENSE")])
def test_setting_a_project_license_writes_its_license_file_or_creates_license(monkeypatch, existing, written):
    site = FakeGitLab()
    site.files.pop((10, "LICENSE"))
    if existing:
        site.files[(10, existing)] = "old"
    batch = MutationBatch("UPDATE", "project_license",
                          pa.table({"old_project_page_url": [f"{BASE}/byteblaze/dotfiles"], "new_license": ["MIT"]}),
                          {"project_page_url": "old_project_page_url"}, {"license": "new_license"})
    result, context = write(site, batch, monkeypatch)
    assert result.status == "complete" and site.files[(10, written)].startswith("MIT License")
    assert landing(context) == [f"{BASE}/byteblaze/dotfiles/-/blob/main/{written}"]



def test_an_issue_edit_assigns_an_existing_issue_by_full_name(monkeypatch):
    site = FakeGitLab()
    write(site, insert("issues", project_page_url=f"{BASE}/byteblaze/dotfiles", title="404 links", description=None,
                       assignee=None, due_date=None), monkeypatch)
    result, context = write(site, insert("issue_edits", issue_page_url=f"{BASE}/byteblaze/dotfiles/-/issues/1",
                                         assignee="Vinta Chen", due_date=None, state=None), monkeypatch)
    assert result.status == "complete" and site.issues[0]["assignees"][0]["username"] == "vinta"
    assert landing(context) == [f"{BASE}/byteblaze/dotfiles/-/issues/1"]


@pytest.mark.parametrize("branch,counted,commits", [("gh-pages", "gh-pages", 3), ("master", "main", 414)])
def test_branch_contributors_count_a_named_branch_or_the_default_one(monkeypatch, branch, counted, commits):
    site = FakeGitLab()
    rows = read(site, "branch_contributors", f"SELECT name, commit_count, counted_branch FROM branch_contributors WHERE "
                f"project_page_url = '{BASE}/byteblaze/dotfiles' AND branch = '{branch}'", monkeypatch)
    assert rows == [{"name": "Vinta Chen", "commit_count": commits, "counted_branch": counted}]


def test_a_page_title_update_keeps_the_rest_of_the_file(monkeypatch):
    site = FakeGitLab()
    site.files[(10, "index.html")] = "<html><head>\n<title>\n  Old\n</title></head><body>x</body></html>"
    batch = MutationBatch("UPDATE", "repository_files",
                          pa.table({"old_project_page_url": [f"{BASE}/byteblaze/dotfiles"], "old_file_path": ["index.html"],
                                    "old_branch": ["main"], "new_html_title": ["GIVE ME SPACE"]}),
                          {"project_page_url": "old_project_page_url", "file_path": "old_file_path", "branch": "old_branch"},
                          {"html_title": "new_html_title"})
    result, context = write(site, batch, monkeypatch)
    assert result.status == "complete"
    assert site.files[(10, "index.html")] == "<html><head>\n<title>GIVE ME SPACE</title></head><body>x</body></html>"


def test_starred_projects_are_readable(monkeypatch):
    site = FakeGitLab()
    site.starred.add(10)
    assert read(site, "stars", "SELECT project_page_url FROM stars", monkeypatch) == [{"project_page_url": f"{BASE}/byteblaze/dotfiles"}]



def test_a_merge_request_branch_named_without_its_folder_is_found(monkeypatch):
    site = FakeGitLab()
    result, context = write(site, insert("merge_requests", project_page_url=f"{BASE}/byteblaze/dotfiles", source_branch="figure-block",
                                         target_branch="main", title=None, reviewer=None, assignee=None, description=None), monkeypatch)
    assert result.status == "complete" and site.merge_requests[0]["source_branch"] == "feature/figure-block"
