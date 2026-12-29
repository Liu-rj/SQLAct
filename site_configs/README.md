# Websites

One file per website. `run.py` takes it with `--site-config`, and the [spec builder](../spec_build/README.md) as its
argument. For a website without a login, four fields are enough, as in [quotes.yml](quotes.yml):

```yaml
name: quotes
url: https://quotes.toscrape.com
table_prefix: quotes_
table_spec: table_specs/quotes_config.json
```

| Field | Meaning |
| --- | --- |
| `name` | The website's name, in small letters. Task files name their website with it. |
| `url` | The address of the start page. `${SHOPPING}` stands for the environment variable `SHOPPING`. |
| `table_spec` | The table spec that `run.py` uses, relative to the main folder. Leave it out until there is one. |
| `login` | How to sign in, [see below](#login). Leave it out if the website needs no login. |
| `read_only` | `true` (the default): `run.py --question` refuses to change the website, and the builder's session is told not to send or change anything. `false`: the session tests every form of the website, including those that send messages or delete records. Use `false` only for a private copy. |

The spec builder also uses these:

| Field | Meaning |
| --- | --- |
| `table_prefix` | The start of every table name, so that the specs of several websites can be combined |
| `survey_places` | The parts of the website to look through first. There is a general default. |
| `other_addresses` | A list of further addresses that the website's data comes from, such as an API on another host. The builder's session can reach nothing else. |
| `hide_specs` | Released specs that the session must not see, because they describe the same data |
| `reset_time` | How long a reset takes, for example `about five minutes` |
| `ready_pages` | Pages that must answer ten times in a row before the website counts as ready after a reset |

## Login

With these fields, `run.py` signs in at the start of a run, unless the login of an earlier run is still valid. The
builder's session signs in the same way.

```yaml
login:
  page: /login
  username: my_user
  password: ${MY_SITE_PASSWORD}
  username_field: "#username"
  password_field: "#password"
  submit: "button[type=submit]"
  check: /account
```

| Field | Meaning |
| --- | --- |
| `page` | The page with the login form |
| `username`, `password` | The account. With `${MY_SITE_PASSWORD}`, the password comes from the environment variable `MY_SITE_PASSWORD` and is not in the file. |
| `username_field`, `password_field`, `submit` | The CSS selectors of the two input fields and of the button. A value that starts with `#` needs quotes. |
| `check` | A page that only signed-in users can open. It shows whether the login still works, so it must not lead signed-in users to another page. |

This covers a form with a user name and a password on one page. Logins with a second step, such as a code by e-mail, and
"Sign in with Google" do not work.

Use a test account. The cookies of the login are stored in `.auth/`, and the builder's session can read the password.

## WebArena

The files of the six WebArena websites take the addresses from the variables that you set in
[step 2 of the setup](../README.md#2-start-the-websites).
