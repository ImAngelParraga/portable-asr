import unittest

from spoken_numbers import format_dictated_numbers


class DictatedNumbersTest(unittest.TestCase):
    def test_numeric_fields(self):
        for spoken, language, expected in (
            ("Cuarenta y dos.", "es", "42"),
            ("Cero cero siete uno.", None, "0071"),
            ("zero zero 7 one", "en", "0071"),
            ("Dos coma cero cinco.", "es-ES", "2,05"),
            ("Dos mil trescientos veintiún.", "es", "2321"),
            ("One hundred and twenty-five.", None, "125"),
            ("Una.", "es", "1"),
            ("Once.", None, "11"),
        ):
            with self.subTest(spoken=spoken):
                self.assertEqual(format_dictated_numbers(spoken, language), expected)

    def test_spanish_alternatives_preserve_the_conjunction(self):
        for language in (None, "auto", "es"):
            for spoken, expected in (
                ("Tienes que hacer esto o lo otro.", "Tienes que hacer esto o lo otro."),
                ("O dos o tres.", "O 2 o 3."),
                ("Cero o uno.", "0 o 1."),
            ):
                with self.subTest(language=language, spoken=spoken):
                    self.assertEqual(format_dictated_numbers(spoken, language), expected)

    def test_letter_o_is_never_zero_in_english(self):
        for spoken, expected in (
            ("Si te parece mucho o poco o correcto o no.", "Si te parece mucho o poco o correcto o no."),
            ("The letter O.", "The letter O."),
            ("o", "o"),
            ("One o five.", "1 o 5."),
            ("Zero.", "0"),
        ):
            with self.subTest(spoken=spoken):
                self.assertEqual(format_dictated_numbers(spoken, "en"), expected)

    def test_spanish_imperative_ten_is_not_a_number(self):
        for language in (None, "en"):
            for spoken, expected in (
                ("Ten cuidado.", "Ten cuidado."),
                ("Por favor, ten paciencia.", "Por favor, ten paciencia."),
                ("Ten en cuenta esto. I have ten apples.", "Ten en cuenta esto. I have 10 apples."),
                ("Give me ten minutes.", "Give me 10 minutes."),
                ("Ten todo items in LA.", "10 todo items in LA."),
                ("Ten thousand people.", "10000 people."),
                ("Ten.", "10"),
            ):
                with self.subTest(language=language, spoken=spoken):
                    self.assertEqual(format_dictated_numbers(spoken, language), expected)

    def test_plural_indefinites_are_never_number_parts(self):
        for language in (None, "es"):
            for spoken, expected in (
                ("Unas detrás de las otras.", "Unas detrás de las otras."),
                ("Unos detrás de los otros.", "Unos detrás de los otros."),
                ("unas", "unas"),
                ("Unas treinta y una cajas.", "Unas 31 cajas."),
                ("unos dos mil euros", "unos 2000 euros"),
            ):
                with self.subTest(language=language, spoken=spoken):
                    self.assertEqual(format_dictated_numbers(spoken, language), expected)

    def test_prose_numbers_stay_as_words(self):
        for spoken, language in (
            ("Cada uno de ellos.", "es"),
            ("Uno de los problemas es este.", None),
            ("Van uno a uno.", None),
            ("No quiero uno nuevo.", "es"),
            ("Los dos son buenos.", None),
            ("Ellos tres vienen.", "es"),
            ("Van de dos en dos.", None),
            ("Una de dos.", None),
            ("Hay que empezar de cero.", "es"),
            ("Uno, que falta tiempo. Y dos, que no hay dinero.", None),
            ("No one knows which one failed.", "en"),
            ("The two are fine.", "en"),
        ):
            with self.subTest(spoken=spoken):
                self.assertEqual(format_dictated_numbers(spoken, language), spoken)

    def test_figures_next_to_prose_words_use_digits(self):
        for spoken, language, expected in (
            ("El punto uno es claro.", None, "El punto 1 es claro."),
            ("Uno, dos, tres.", "es", "1, 2, 3."),
            ("Del uno al veinte.", None, "Del 1 al 20."),
            ("De cero a diez.", "es", "De 0 a 10."),
            ("Uno de cada dos falla.", "es", "1 de cada 2 falla."),
            ("El uno de enero.", None, "El 1 de enero."),
            ("Las dos o tres veces.", "es", "Las 2 o 3 veces."),
            ("Quedamos a las dos.", None, "Quedamos a las 2."),
            ("Los dos mil euros.", "es", "Los 2000 euros."),
            ("Hay treinta y uno.", None, "Hay 31."),
            ("Step one takes two minutes.", "en", "Step 1 takes 2 minutes."),
        ):
            with self.subTest(spoken=spoken):
                self.assertEqual(format_dictated_numbers(spoken, language), expected)

    def test_prose_and_literal_boundaries(self):
        for spoken, language, expected in (
            ("Una caja tiene once piezas y un sello.", "es", "Una caja tiene 11 piezas y un sello."),
            ("Hay treinta y una cajas.", None, "Hay 31 cajas."),
            ("Use two in two.txt.\n\nThen three.", "en", "Use 2 in two.txt.\n\nThen 3."),
            ("I once said twenty-five.", None, "I once said 25."),
            ("Hay 20 mil.", "es", "Hay 20 mil."),
            ("Una casa y un coche.", None, "Una casa y un coche."),
            ("Use `two` or /two and add five.", "en", "Use `two` or /two and add 5."),
            ("Le dos.", "fr", "Le dos."),
        ):
            with self.subTest(spoken=spoken):
                self.assertEqual(format_dictated_numbers(spoken, language), expected)
