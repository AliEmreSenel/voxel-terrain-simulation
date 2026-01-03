use std::env;
use std::fs;
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=src/world_gen");

    let out_dir = env::var_os("OUT_DIR").unwrap();
    let dest_path = Path::new(&out_dir).join("auto_worlds.rs");
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();

    let mut mod_decls = Vec::new();
    let mut enum_variants = Vec::new();
    let mut struct_fields = Vec::new();
    let mut match_arms = Vec::new();

    let entries = fs::read_dir("src/world_gen").expect("Could not read world_gen dir");

    for entry in entries {
        let entry = entry.unwrap();
        let path = entry.path();

        if path.extension().map_or(false, |e| e == "rs")
            && path.file_stem().map_or(false, |s| s != "mod")
        {
            let stem = path.file_stem().unwrap().to_string_lossy();
            let mod_name = stem.to_string();
            let pascal_name = to_pascal_case(&mod_name);

            // Generate a readable Title: "perlin_noise" -> "Perlin Noise World"
            let nice_title = format!("{} World", to_title_case(&mod_name));

            let full_path = Path::new(&manifest_dir)
                .join("src/world_gen")
                .join(path.file_name().unwrap());
            let full_path_str = full_path.to_string_lossy().replace("\\", "/");

            mod_decls.push(format!(
                "#[path = \"{}\"] pub mod {};",
                full_path_str, mod_name
            ));

            enum_variants.push(format!("    {},", pascal_name));

            // MAGICAL PART: Grouping
            // We inject 'next_help_heading' before flattening
            struct_fields.push(format!(
                "    #[command(flatten, next_help_heading = \"{}\")] pub {}_cfg: {}::Config,",
                nice_title, mod_name, mod_name
            ));

            match_arms.push(format!(
                "            WorldKind::{} => {{ \n                let w = {}::create(global, &params.{}_cfg); \n                crate::svo::build_svo_par(&w, global.size, prog) \n            }}",
                pascal_name, mod_name, mod_name
            ));
        }
    }

    let code = format!(
        r#"
        // AUTO-GENERATED
        {mod_decls}

        #[derive(clap::ValueEnum, Clone, Debug, Default)]
        pub enum WorldKind {{
            #[default]
            {enum_variants}
        }}

        #[derive(clap::Args, Debug, Clone)]
        pub struct WorldParams {{
            {struct_fields}
        }}

        impl WorldKind {{
            pub fn build(&self, global: &crate::GlobalConfig, params: &WorldParams, prog: &mut crate::svo::BuildProgress) -> crate::svo::Svo {{
                match self {{
                    {match_arms}
                }}
            }}
        }}
        "#,
        mod_decls = mod_decls.join("\n"),
        enum_variants = enum_variants.join("\n"),
        struct_fields = struct_fields.join("\n"),
        match_arms = match_arms.join("\n")
    );

    fs::write(&dest_path, code).unwrap();
}

// Helpers for formatting strings
fn to_pascal_case(s: &str) -> String {
    s.split('_').map(|w| capitalize(w)).collect()
}

fn to_title_case(s: &str) -> String {
    s.split('_')
        .map(|w| capitalize(w))
        .collect::<Vec<_>>()
        .join(" ")
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        None => String::new(),
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
    }
}

