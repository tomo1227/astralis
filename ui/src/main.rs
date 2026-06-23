use eframe::egui;
use egui::{ColorImage, TextureHandle};
use rfd::FileDialog;

struct AstralisApp {
    texture: Option<TextureHandle>,
    message: String,
}

impl Default for AstralisApp {
    fn default() -> Self {
        Self {
            texture: None,
            message: String::new(),
        }
    }
}

fn main() -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions::default();

    eframe::run_native(
        "Astralis 🌌",
        options,
        Box::new(|_cc| Ok(Box::new(AstralisApp::default()))),
    )
}

impl eframe::App for AstralisApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {

        egui::CentralPanel::default().show(ctx, |ui| {

            ui.heading("Astralis");
            ui.separator();

            if ui.button("Load RAW").clicked() {
                if let Some(path) = FileDialog::new()
                    .add_filter("RAW", &["cr2", "nef", "arw", "dng"])
                    .pick_file()
                {
                    match core::load_raw(path.to_str().unwrap()) {
                        Ok(img) => {
                            let color_image = raw_to_color_image(&img);
                            self.texture = Some(
                                ui.ctx().load_texture(
                                    "raw",
                                    color_image,
                                    Default::default(),
                                )
                            );
                            self.message = format!("Loaded: {}x{}", img.width, img.height);
                        }
                        Err(e) => {
                            self.message = format!("Error: {}", e);
                        }
                    }
                }
            }

            ui.label(&self.message);
            ui.separator();

            if let Some(tex) = &self.texture {
                ui.image(tex);
            }
        });
    }
}

fn raw_to_color_image(img: &core::RawImage) -> ColorImage {

    let pixels: Vec<egui::Color32> = img.pixels.iter()
        .map(|v| {
            let gray = (v.clamp(0.0_f32, 1.0_f32) * 255.0) as u8;
            egui::Color32::from_gray(gray)
        })
        .collect();

    ColorImage::new(
        [img.width, img.height],
        pixels,
    )
}
