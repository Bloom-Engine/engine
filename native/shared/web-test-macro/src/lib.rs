//! `#[test]` for the golden tests in a browser: the function stays as written and is also
//! exported as `test:<module path>::<name>`, so a runner finds the tests in the wasm file's
//! exports and runs each in an instance of its own. An ignored test is `ignored:...`.
use proc_macro::{TokenStream, TokenTree};

#[proc_macro_attribute]
pub fn test(_arguments: TokenStream, item: TokenStream) -> TokenStream {
    let tokens: Vec<TokenTree> = item.clone().into_iter().collect();
    let at = tokens
        .iter()
        .position(|t| matches!(t, TokenTree::Ident(i) if i.to_string() == "fn"));
    let name = match at.and_then(|at| tokens.get(at + 1)) {
        Some(TokenTree::Ident(name)) => name.to_string(),
        _ => {
            return "compile_error!(\"#[test] needs a function\");"
                .parse()
                .unwrap()
        }
    };
    let ignored = tokens.windows(2).any(|w| {
        matches!(&w[0], TokenTree::Punct(p) if p.as_char() == '#')
            && matches!(&w[1], TokenTree::Group(g) if g.stream().to_string().starts_with("ignore"))
    });
    let kind = if ignored { "ignored" } else { "test" };
    let export: TokenStream = format!(
        "const _: () = {{ #[export_name = concat!(\"{kind}:\", module_path!(), \"::{name}\")] \
         extern \"C\" fn run() {{ {name}() }} }};"
    )
    .parse()
    .unwrap();
    let mut out: TokenStream = "#[allow(unused_attributes)]".parse().unwrap();
    out.extend(item);
    out.extend(export);
    out
}
